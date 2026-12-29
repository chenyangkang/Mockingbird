"""Acoustic comparisons that can be combined as a short list of voting rules."""

from itertools import groupby

import numpy as np
from scipy import ndimage, signal

from .phrase_program import ridge
from .retrieval import RATE, unit
from .voice import voice_track

QUANTILES = (0.15, 0.35, 0.5, 0.65, 0.85)
# A distance equal to the scale halves a feature's vote.
SCALES = {
    "pace": 0.45,
    "gaps": 0.40,
    "duration": 0.40,
    "duty": 0.14,
    "regularity": 0.20,
    "pulse": 0.24,
    "echo": 0.18,
    "accents": 0.32,
    "range": 0.16,
    "steps": 0.14,
    "direction": 0.18,
    "motion": 0.12,
    "melody": 0.25,
    "clarity": 0.28,
}


def traits(wave, imitation):
    """A phrase starts at the first audible event and ends at the last."""
    wave = np.asarray(wave, dtype="f")
    if wave.ndim != 1 or len(wave) < RATE // 10 or not np.isfinite(wave).all():
        raise ValueError("请录制一段清晰的模仿声。")
    wave = wave - wave.mean()
    if abs(wave).max() < 1e-5:
        raise ValueError("录音里没有可辨认的声音。")
    if imitation:
        hz, energy, valid, share = voice_track(wave)
    if not imitation or share < 0.20:
        hz, energy, valid = ridge(wave)
    floor, high = np.percentile(energy, [10, 98])
    amp = ndimage.gaussian_filter1d(
        np.clip((energy - floor) / max(1e-9, high - floor), 0.0, 1.0) ** 0.7, 1.5
    )
    on = np.flatnonzero(amp > 0.18)
    if len(on) < 3:
        raise ValueError("请靠近麦克风，模仿一句有起伏的声音。")
    cut = slice(on[0], on[-1] + 1)
    amp = amp[cut]
    valid = valid[cut] & (amp > 0.18)
    peaks = signal.find_peaks(np.pad(amp, 1), distance=7, prominence=0.19)[0]
    gaps = np.diff(peaks)
    if not gaps.size:
        gaps = np.array([len(amp)])
    runs = [sum(1 for _ in group) for loud, group in groupby(amp > 0.28) if loud]
    run = np.array(runs or [1])

    def sample(x):
        return np.interp(np.linspace(0, len(x) - 1, 48), np.arange(len(x)), x)

    def quantiles(x):
        return np.quantile(x, QUANTILES)

    centered = amp - amp.mean()
    spectrum = abs(np.fft.rfft(centered, n=max(1024, 2 * len(amp))))
    pulse = np.interp(np.geomspace(0.5, 16, 72), np.linspace(0, 50, len(spectrum)), spectrum)
    ac = np.fft.irfft(spectrum**2)[: len(amp)]
    ac = ac / max(ac[0], 1.0e-9)
    echo = np.interp(np.geomspace(7, 150, 36), np.arange(len(ac)), ac, right=0.0)
    pitch = np.zeros(len(amp))
    if valid.sum() >= 6:
        v = ndimage.median_filter(np.log2(hz[cut][valid]), size=5)
        pitch[valid] = v - np.median(v)
    directions, changes = [], []
    for lag in (4, 9, 20, 40, 80):
        diff = (pitch[lag:] - pitch[:-lag])[valid[lag:] & valid[:-lag]]
        if not len(diff):
            diff = np.zeros(1)
        directions.extend([np.mean(diff > 0.045), np.mean(diff < -0.045)])
        changes.append(np.median(abs(diff)))
    steps = np.diff(pitch[peaks[valid[peaks - 1]] - 1])
    return {
        "pace": [np.log((len(peaks) + 0.5) * 100 / (len(amp) + 10))],
        "gaps": np.log(quantiles(gaps) + 3),
        "duration": np.log(quantiles(run) + 3),
        "duty": [amp.mean(), np.mean(amp > 0.40)],
        "regularity": [np.std(np.log(gaps + 3)), np.std(np.log(run + 3))],
        "pulse": unit(ndimage.gaussian_filter1d(pulse, 1.3)),
        "echo": echo,
        "accents": unit(sample(centered)),
        "range": quantiles(pitch[valid]) if valid.any() else np.zeros(5),
        "steps": quantiles(steps) if len(steps) else np.zeros(5),
        "direction": directions,
        "motion": changes,
        "melody": unit(sample(amp * pitch)),
        "clarity": [valid.sum() / max(1, (amp > 0.18).sum())],
    }


def stack(tracks):
    return {key: np.array([row[key] for row in tracks], dtype="f") for key in SCALES}


def votes(query, library, keys):
    columns = []
    for key in keys:
        q, r = query[key], library[key]
        if key in ("accents", "melody", "pulse"):
            distance = np.maximum(0.0, 1 - r @ np.asarray(q, dtype="f"))
        else:
            distance = abs(r - np.asarray(q, dtype="f")).mean(1)
        similarity = np.exp2(-distance / SCALES[key])
        if key in ("range", "steps", "motion", "direction", "melody"):
            usable = (query["clarity"][0] > 0.15) & (library["clarity"][:, 0] > 0.15)
            similarity = np.where(usable, similarity, 0.5)
        columns.append(similarity)
    return np.column_stack(columns)


def order(scores, labels, allowed):
    """Combine the closest recording and mean support for each species."""
    ids = np.flatnonzero(allowed)
    if not len(ids):
        raise ValueError("所选鸟种没有可用于比较的录音。")
    ids = ids[np.argsort(-scores[ids], kind="stable")]
    _, first, groups = np.unique(labels[ids], return_index=True, return_inverse=True)
    means = np.bincount(groups, scores[ids]) / np.bincount(groups)
    best = ids[first]
    combined = 0.5 * (scores[best] + means)
    return best[np.argsort(-combined, kind="stable")]
