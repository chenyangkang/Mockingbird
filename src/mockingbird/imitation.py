"""Forward model of an imitation. Only bird recordings are needed to build the library."""

from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from scipy.special import logsumexp

from .phrase_program import ridge
from .retrieval import RATE
from .sound_rules import order
from .voice import voice_track
from .window_search import starts, WINDOW, ordered_paths

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/06_imitation_mechanism/v1"
INDEX = FOLDER / "patterns.npz"
TERMS = ("count", "duration", "spacing", "accent", "contour", "bend")
STYLES = ("保留细节", "合并快音", "只留重音", "重复短句")
POINTS = 12


def events(hz, energy, valid):
    """Encode each audible event by its time, width, strength, pitch and pitch change."""
    base, high = np.percentile(energy, [10, 98])
    smooth = ndimage.gaussian_filter1d(
        np.clip((energy - base) / max(high - base, 1.0e-9), 0.0, 1.0) ** 0.7, 1.4
    )
    profile = np.pad(smooth, 1)
    peaks = signal.find_peaks(profile, height=0.20, prominence=0.14, distance=5)[0]
    if not len(peaks):
        return np.empty((0, 6))
    width, _, left, right = signal.peak_widths(profile, peaks, rel_height=0.7)
    notes = []
    for i, p in enumerate(peaks):
        start = max(0, int(left[i]) - 1)
        end = min(len(hz), int(np.ceil(right[i])))
        f = hz[start:end][valid[start:end]]
        pitch = bend = 0.0
        reliable = len(f) >= 3
        if reliable:
            f = np.log2(f)
            edge = max(1, len(f) // 3)
            pitch = np.median(f)
            bend = np.median(f[-edge:]) - np.median(f[:edge])
        notes.append(((p - 1) * 0.01, width[i] * 0.01, profile[p], pitch, bend, float(reliable)))
    return np.asarray(notes)


def imitate(notes, min_gap, pitch_scale, speed, threshold, repeat=False):
    """Retain salient attacks and compress rapid runs to what the mouth can articulate."""
    if not len(notes):
        return notes.copy()
    loud = notes[:, 2]
    keep = []
    for i in np.argsort(-loud, kind="stable"):
        if loud[i] >= threshold * loud.max() and all(
            abs(notes[i, 0] - notes[j, 0]) >= min_gap for j in keep
        ):
            keep.append(i)
    out = notes[sorted(keep)].copy()
    out[:, 0] = (out[:, 0] - out[0, 0]) * speed
    out[:, 1] = np.clip(out[:, 1] * speed, min_gap * 0.55, 1.6)
    good = out[:, 5] > 0
    if good.any():
        out[good, 3] = np.clip((out[good, 3] - np.median(out[good, 3])) * pitch_scale, -0.9, 0.9)
        out[good, 4] = np.clip(out[good, 4] * pitch_scale, -0.9, 0.9)
    if repeat and len(out) <= 3:
        extra = out.copy()
        extra[:, 0] += out[-1, 0] + max(0.28, out[-1, 1] + 0.13)
        out = np.vstack([out, extra])
    return out


def performances(notes):
    # These are hypotheses about articulation, not estimates for particular languages.
    return (
        imitate(notes, 0.055, 0.90, 1.0, 0.18),
        imitate(notes, 0.125, 0.55, 1.15, 0.32),
        imitate(notes, 0.195, 0.35, 1.3, 0.52),
        imitate(notes, 0.125, 0.55, 1.1, 0.32, repeat=True),
    )


def describe_notes(notes):
    """Resample by event order, preserving long and short intervals between events."""
    if not len(notes):
        return np.zeros((7, POINTS), dtype="f")
    time, width, loud, pitch, bend, valid = notes.T
    grid = np.linspace(0, len(notes) - 1, POINTS)

    def curve(x):
        return np.interp(grid, np.arange(len(x)), x)

    delta = np.diff(time)
    if not len(delta):
        delta = np.array([0.25])
    reliable = valid > 0
    relative = pitch.copy()
    if reliable.any():
        relative[reliable] -= np.median(pitch[reliable])
    return np.array(
        [
            np.full(POINTS, np.log(len(notes))),
            curve(np.log(0.04 + width)),
            curve(np.log(0.04 + delta)),
            curve(loud / max(loud.max(), 1.0e-6)),
            curve(np.clip(relative, -1.0, 1.0)),
            curve(np.clip(bend, -0.9, 0.9)),
            curve(valid),
        ],
        dtype="f",
    )


def track(wave, imitation=False):
    x = np.asarray(wave, dtype="f")
    if x.ndim != 1 or len(x) < RATE // 10 or not np.isfinite(x).all() or np.ptp(x) < 1e-5:
        raise ValueError("没有听到清楚的声音，请重新录制。")
    x = x - x.mean()
    if imitation:
        hz, amplitude, valid, share = voice_track(x)
    if not imitation or share < 0.2:
        hz, amplitude, valid = ridge(x)
    first, last = 0, len(x)
    if imitation:
        a, b = np.percentile(amplitude, [10, 98])
        active = np.flatnonzero(amplitude > a + 0.15 * (b - a))
        if not len(active):
            raise ValueError("请录制一小句有起伏的声音。")
        first = max(0, active[0] - 3) * 160
        last = min(last, (active[-1] + 4) * 160)
    return hz, amplitude, valid, first, last


def phrases(wave, imitation=False):
    hz, amplitude, valid, first, last = track(wave, imitation)
    for start in first + starts(last - first):
        section = slice(start // 160, (start + WINDOW) // 160 + 1)
        yield int(start), events(hz[section], amplitude[section], valid[section])


def similarities(query, templates):
    """Missing pitch in an attack carries no evidence for or against a match."""
    delta = abs(templates[:, :6] - query[:6])
    error = delta.mean(-1)
    mask = (templates[:, 6] > 0.65) & (query[6] > 0.65)
    error[:, 4:6] = (delta[:, 4:6] * mask[:, None]).sum(-1) / np.maximum(1, mask.sum(-1))[:, None]
    sim = np.exp2(-error / np.array([0.60, 0.55, 0.48, 0.24, 0.22, 0.16], dtype="f"))
    sim[mask.sum(-1) < 3, 4:6] = 0.5
    return sim


def load(path=INDEX):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def rank(wave, bank, candidates=None, exclude=None):
    q = [notes for _, notes in phrases(wave, imitation=True)]
    if not any(len(row) for row in q):
        raise ValueError("请录制一小句有起伏的声音。")
    scores = []
    for notes in q:
        if len(notes):
            s = similarities(describe_notes(notes), bank["patterns"])[:, bank["selected"]].mean(1)
            s[~bank["audible"]] = 0.0
        else:
            s = np.full(len(bank["patterns"]), 0.5)
        scores.append(s.reshape(-1, len(STYLES)))
    # Follow one style through the whole performance. Compensate for file length.
    owner = bank["owner"]
    first = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    lengths = np.diff(np.r_[first, len(owner)])
    path_scores, spans = [], []
    for variant in np.stack(scores).transpose(2, 0, 1):
        best, begin = ordered_paths(variant, owner)
        pooled = 0.08 * np.log(np.add.reduceat(np.exp(best / 0.08), first) / lengths)
        path_scores.append(pooled)
        spans.append((best, begin))
    support = np.array(path_scores)
    score = 0.08 * (logsumexp(support / 0.08, axis=0) - np.log(len(STYLES)))
    keep = np.ones(len(first), bool)
    if candidates is not None:
        keep &= np.isin(bank["label"], list(candidates))
    if exclude is not None:
        keep &= bank["group"] != exclude
    for i in order(score, bank["label"], keep):
        variant = int(support[:, i].argmax())
        best, begin = spans[variant]
        start = first[i]
        end = start + best[start : start + lengths[i]].argmax()
        row = {
            k: str(bank[k][i]) for k in ("label", "zh", "group", "source", "license", "author", "audio")
        }
        row.update(
            style=STYLES[variant],
            start=bank["starts"][begin[end]] / RATE,
            end=min(bank["samples"][i], bank["starts"][end] + WINDOW) / RATE,
        )
        yield row
