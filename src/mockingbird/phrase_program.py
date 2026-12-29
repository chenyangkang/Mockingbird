"""Match an imitation to a library with a small arithmetic expression over sound patterns."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .retrieval import RATE
from .voice import HOP as FRAME, signature, voice_track
from .window_search import WINDOW, starts

TERMS = ("pace", "duty", "pulse", "accents", "pitch", "movement", "span")


def features(wave, *, imitation):
    """Return one signature per overlapping window, with no pretrained features."""
    wave = np.asarray(wave, dtype="f")
    if wave.ndim != 1 or len(wave) < RATE // 10 or not np.isfinite(wave).all():
        raise ValueError("Record a longer, clear phrase.")
    wave = wave - wave.mean()
    if np.max(abs(wave)) < 1e-5:
        raise ValueError("No audible phrase.")
    # A periodic human voice has a low fundamental even when a vowel emphasizes a harmonic.
    voiced = False
    if imitation:
        hz, energy, valid, share = voice_track(wave)
        voiced = share >= 0.20 and valid.sum() >= 6
    if not voiced:
        hz, energy, valid = ridge(wave)
    if imitation:
        floor, high = np.percentile(energy, [10, 98])
        on = np.flatnonzero(energy > floor + 0.12 * (high - floor))
        if not len(on):
            raise ValueError("No audible phrase.")
        left = max(0, on[0] - 2)
        right = min(len(energy), on[-1] + 3)
    else:
        left, right = 0, len(energy)
    offsets = starts(min(len(wave), (right - left) * FRAME)) + left * FRAME
    rows = []
    for start in offsets:
        sl = slice(start // FRAME, (start + WINDOW) // FRAME + 1)
        rows.append(signature(hz[sl], energy[sl], valid[sl]))
    result = np.stack(rows)
    if imitation and not result[:, 0].any():
        raise ValueError("Too little variation to measure a phrase.")
    return result, offsets


def ridge(wave):
    """Subtract steady noise in each band and retain the most prominent frequency."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, 256), 512)[::FRAME]
    hz, level, valid = [], [], []
    for i in range(0, len(frames), 600):
        spec = abs(np.fft.rfft(frames[i : i + 600] * np.hanning(512), n=1024))[:, 13:470]
        mag = np.maximum(0.0, spec - 0.8 * np.percentile(spec, 20, axis=0))
        peak = mag.max(1)
        hz.append((13 + mag.argmax(1)) * RATE / 1024)
        level.append(peak)
        valid.append(peak**2 > 0.07 * (mag**2).sum(1))
    return ndimage.median_filter(np.concatenate(hz), 5), np.concatenate(level), np.concatenate(valid)


@dataclass
class Bank:
    rows: np.ndarray
    offsets: np.ndarray
    owner: np.ndarray
    labels: np.ndarray
    groups: np.ndarray

    @classmethod
    def from_tracks(cls, tracks, labels, groups):
        rows, offsets = zip(*tracks)
        owner = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
        return cls(
            np.vstack(rows), np.concatenate(offsets), owner, np.asarray(labels), np.asarray(groups)
        )


def comparisons(q, r):
    """All terms range from zero to one. Half is neutral when pitch is unavailable."""

    def difference(k):
        return abs(q[:, None, k] - r[None, :, k])

    def dot(start, stop):
        return np.clip(q[:, start:stop] @ r[:, start:stop].T, -1.0, 1.0)

    has_pitch = (q[:, None, 117] > 0.02) & (r[None, :, 117] > 0.02)

    def tone(x):
        return np.where(has_pitch, x, 0.5)

    return dict(
        pace=np.exp(-2 * difference(1) - 0.4 * difference(3)),
        duty=np.exp(-4 * difference(2) - 0.7 * difference(4)),
        pulse=dot(69, 117),
        accents=0.5 + 0.5 * dot(5, 69),
        pitch=tone(0.5 + 0.5 * dot(126, 190)),
        movement=tone(np.exp(-np.mean(abs(q[:, None, 118:126] - r[None, :, 118:126]), axis=2) * 4)),
        span=tone(np.exp(-2 * difference(117))),
    )


def expression(tree, terms):
    """Interpret only the three named operations and seven acoustic terms."""
    if isinstance(tree, str):
        return terms[tree]
    op, left, right = tree
    a, b = expression(left, terms), expression(right, terms)
    if op == "mean":
        return (a + b) * 0.5
    if op == "both":
        return np.sqrt(np.maximum(a * b, 0.0))
    if op == "min":
        return np.minimum(a, b)
    raise ValueError(op)


def align(scores, bank):
    """Follow all query windows in order. Never cross an audio file boundary."""
    # Leading dimensions can contain several candidate programs during discovery.
    owner = bank.owner
    forward = np.r_[False, owner[1:] == owner[:-1]]
    two = forward & np.roll(forward, 1)
    best = scores[..., 0, :]
    start = np.broadcast_to(np.arange(len(owner)), best.shape)
    for t in range(1, scores.shape[-2]):
        one = np.where(forward, np.roll(best, 1, axis=-1), -np.inf)
        skip = np.where(two, np.roll(best, 2, axis=-1) - 0.025, -np.inf)
        stay = best - 0.025
        start = np.where(
            (one > stay) & (one >= skip),
            np.roll(start, 1, axis=-1),
            np.where((skip > stay) & (skip > one), np.roll(start, 2, axis=-1), start),
        )
        best = np.maximum(np.maximum(stay, one), skip) + scores[..., t, :]
    best = best / scores.shape[-2]
    first = np.flatnonzero(~forward)
    count = np.diff(np.r_[first, len(owner)])
    # Average over possible endpoints to limit the advantage of long files.
    file_scores = 0.08 * np.log(np.add.reduceat(np.exp(best / 0.08), first, axis=-1) / count)
    return file_scores, best, start


def score(query, bank, programs):
    terms = comparisons(query, bank.rows)
    scores = np.stack([expression(tree, terms) for tree in programs])
    scores[..., bank.rows[:, 0] == 0] = 0
    scores[:, query[:, 0] == 0, :] = 0.5
    return align(scores, bank)


def rank_files(scores, bank, exclude=None, candidates=None):
    """Rank by the best source per species, with stable tie-breaking."""
    allowed = bank.groups != exclude if exclude is not None else np.ones(len(bank.labels), bool)
    if candidates is not None:
        allowed &= np.isin(bank.labels, list(candidates))
    ids = np.flatnonzero(allowed)
    ordered = ids[np.argsort(-scores[ids], kind="stable")]
    _, first = np.unique(bank.labels[ordered], return_index=True)
    return ordered[np.sort(first)]


def identify(wave, bank, tree, exclude=None, candidates=None):
    query, _ = features(wave, imitation=True)
    scores, best, starts_at = score(query, bank, [tree])
    order = rank_files(scores[0], bank, exclude, candidates)
    for i in order:
        endpoints = np.flatnonzero(bank.owner == i)
        end = endpoints[best[0, endpoints].argmax()]
        begin = starts_at[0, end]
        yield int(i), float(scores[0, i]), int(bank.offsets[begin]), int(bank.offsets[end] + WINDOW)
