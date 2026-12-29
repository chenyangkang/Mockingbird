"""Measure attack, noise and sustained spectral colour without transcribing speech."""

from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .retrieval import RATE

INDEX = Path(__file__).resolve().parents[2] / "data/08_timbre/v1/index.npz"
NAMES = ("起音变化", "声音的嘈杂程度", "高低频分布")
GROUPS = ("attack", "noise", "colour")
HOP = RATE // 100
FRAME = 512
FREQ = np.fft.rfftfreq(FRAME, d=1 / RATE)[4:241]


def profile(wave):
    """Three measurements per group. The time axis is sampled at 10 ms intervals."""
    x = np.asarray(wave, dtype="f")
    if x.ndim != 1 or len(x) < RATE // 10 or not np.isfinite(x).all() or np.ptp(x) < 1e-5:
        raise ValueError("请录制一小句清楚的声音。")
    x = x - x.mean()
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, FRAME // 2), FRAME)[::HOP]
    mag = abs(np.fft.rfft(windows * np.hanning(FRAME).astype("f"), axis=1)[:, 4:241])
    mag = np.maximum(mag - 0.7 * np.percentile(mag, 10, axis=0), 0.0)
    power = mag**2
    energy = np.sqrt(power.sum(1))
    energy /= max(np.percentile(energy, 98), energy.max() * 0.05, 1.0e-10)
    # Select the left edge and loud centre of each prominent syllable-like event.
    smooth = ndimage.gaussian_filter1d(np.minimum(energy, 1.5), 1.0)
    curve = np.pad(smooth, 1)
    peaks = signal.find_peaks(curve, height=0.18, prominence=0.14, distance=8)[0]
    if not len(peaks):
        raise ValueError("录音中没有可辨认的起音。")
    left = signal.peak_widths(curve, peaks, rel_height=0.80)[2] - 1
    peaks -= 1
    start = np.maximum(0, np.round(left).astype(int))
    onset = np.minimum(peaks[:, None], np.maximum(0, start[:, None] + np.arange(-1, 4)))
    middle = np.clip(peaks[:, None] + np.arange(-1, 2), 0, len(power) - 1)
    distribution = power / np.maximum(power.sum(1, keepdims=True), 1.0e-20)
    entropy = -(distribution * np.log(np.maximum(distribution, 1.0e-20))).sum(1) / np.log(len(FREQ))
    high = distribution[:, FREQ >= 3500].sum(1)

    # Weight onset and centre summaries by energy so silent frames do not contribute.
    def average(v, idx):
        return (v[idx] * energy[idx]).sum(1) / np.maximum(energy[idx].sum(1), 1.0e-12)

    attack = (
        average(high, onset) - average(high, middle),
        average(entropy, onset) - average(entropy, middle),
        (smooth[peaks] - smooth[start]) / np.maximum(1, peaks - start),
    )
    focus = ndimage.uniform_filter1d(distribution, 5, axis=1, mode="constant").max(1) * 5
    similarity = np.sqrt(distribution[1:] * distribution[:-1]).sum(1).clip(0, 1)
    change = 1.0 - np.pad(similarity, (1, 0), mode="edge")
    noise = (
        average(entropy, middle),
        average(1.0 - focus, middle),
        average(change, middle),
    )
    colour = (
        average(distribution[:, FREQ < 900].sum(1), middle),
        average(distribution[:, FREQ >= 2200].sum(1), middle),
        average(distribution @ np.log2(FREQ), middle),
    )
    return np.median(np.asarray((attack, noise, colour)), axis=-1)


def percentile(x, calibration):
    """Use the midrank of an observation within its own domain, with ties split."""
    values = np.asarray(x)
    sample = np.asarray(calibration)
    return (sample < values).mean(0) + (sample == values).mean(0) * 0.5


def calibrate(references, birds, people):
    """Cache the expected vote for each reference on the human calibration set."""
    ref = np.stack([percentile(x, birds) for x in references])
    null = np.stack([percentile(x, people) for x in people])
    offset = np.mean([np.mean(abs(q - ref), axis=-1) for q in null], axis=0)
    return dict(timbre=ref, expected=offset, people=np.sort(people, axis=0))


def compare(query, bank):
    q = percentile(query, bank["people"])
    return bank["expected"] - np.abs(q - bank["timbre"]).mean(-1)


def extend(bank, path=INDEX):
    """Combine two aligned indexes without mutating the cached baseline."""
    with np.load(path, allow_pickle=False) as extra:
        if not np.array_equal(bank["audio"], extra["audio"]):
            raise ValueError("音色库与参考录音不一致，请重新生成音色库。")
        return {**bank, **dict(extra)}
