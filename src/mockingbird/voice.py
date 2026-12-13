"""Follow a hummed or syllabic phrase independently of register and vowel."""

import numpy as np
from scipy import signal, ndimage

from .retrieval import RATE

HOP = RATE // 100


def voice_track(wave):
    """Estimate periodicity and the shortest strong period every 10 ms."""
    x = signal.sosfilt(signal.butter(3, [70, 2500], fs=RATE, btype="bandpass", output="sos"), wave)
    x = signal.resample_poly(x, 1, 2)
    # Normalized autocorrelation. Restrict memory for long phone recordings.
    width = 384
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, width // 2), width)[:: HOP // 2]
    energy = np.sqrt(np.mean(frames**2, 1))
    f0, periodicity = [], []
    for j in range(0, len(frames), 384):
        chunk = frames[j : j + 384]
        fft = np.fft.rfft(chunk, n=768)
        ac = np.fft.irfft(abs(fft) ** 2, n=768)[:, :117]
        sums = np.pad(np.cumsum(chunk**2, axis=1), ((0, 0), (1, 0)))
        lags = np.arange(117)
        norm = sums[:, width - lags] + sums[:, -1, None] - sums[:, lags]
        ac *= 2 / (norm + 1e-10)
        peak = (ac >= np.roll(ac, 1, axis=1)) & (ac > np.roll(ac, -1, axis=1))
        # Reject a narrow, high whistle whose shortest period is above the voice range.
        peak[:, :3] = False
        peak[:, -1] = False
        best = np.where(peak, ac, 0).max(1)
        strong = peak & (ac >= np.maximum(0.48, best * 0.86)[:, None])
        p = np.argmax(strong, 1)
        idx = np.arange(len(p))
        a, b, c = ac[idx, p - 1], ac[idx, p], ac[idx, p + 1]
        fine = p + np.clip((a - c) / np.maximum(2 * (2 * b - a - c), 1e-8), -0.5, 0.5)
        f0.extend(8000 / np.maximum(fine, 1))
        periodicity.extend(np.where(p > 0, b, 0))
    hz, confidence = np.asarray(f0), np.asarray(periodicity)
    energy /= max(np.percentile(energy, 98), 1e-8)
    audible = energy > 0.10
    periodic = audible & (confidence > 0.53) & (hz >= 74) & (hz <= 520)
    periodic = ndimage.binary_opening(periodic, iterations=1)
    share = float(periodic.sum() / max(1, audible.sum()))
    return hz, energy, periodic, share


def pitched_phrase(wave):
    """Reconstruct relative pitch and syllable amplitude, suppressing consonant noise."""
    hz, loud, valid, share = voice_track(wave)
    voiced = np.flatnonzero(valid)
    if len(voiced) < 6:
        return None, share
    pitch = np.log2(hz[valid])
    pitch = np.interp(np.arange(len(loud)), voiced, pitch - np.median(pitch))
    contour = ndimage.gaussian_filter1d(ndimage.median_filter(pitch, 5), 1.1)
    shape = np.clip(1.5 * contour, -1, 1)
    amp = np.minimum(loud, 1.3) ** 0.75
    # Unvoiced attacks still mark the beat. They do not establish the pitch.
    amp *= valid
    amp = ndimage.gaussian_filter1d(amp, 1.4)
    grid = np.arange(len(wave)) / HOP
    t = np.arange(len(amp))
    freq = np.interp(grid, t, 1350 * 2**shape)
    melody = np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.interp(grid, t, amp)
    return melody.astype("f"), share


def bird_track(wave):
    """Follow the dominant frequency of a bird recording, sampled at 100 Hz."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, 256), 512)[::HOP]
    spectrum = abs(np.fft.rfft(frames * np.hanning(512), n=1024))[:, 13:470]
    loud = spectrum.max(1)
    hz = ndimage.median_filter(spectrum.argmax(1) + 13, 3) * RATE / 1024
    return hz, loud, loud > 0.12 * np.percentile(loud, 98)


def signature(hz, energy, valid):
    """Encode beat timing and *observed* pitch at a relative scale, ignoring vowels."""
    from .retrieval import unit

    low, high = np.percentile(energy, [12, 98])
    amp = np.clip((energy - low) / max(high - low, 1e-8), 0.0, 1.0) ** 0.65
    amp = ndimage.gaussian_filter1d(amp, 1.6)
    on = np.flatnonzero(amp > 0.15)
    if len(on) < 3:
        return np.zeros(190, dtype="f")
    span = slice(on[0], on[-1] + 1)
    amp = amp[span]
    beats = signal.find_peaks(np.pad(amp, 1), distance=7, prominence=0.18)[0]
    gaps = np.diff(beats)
    stats = [
        np.log1p(len(beats)),
        np.log1p(100 * len(beats) / len(amp)),
        amp.mean(),
        np.log1p(np.median(gaps)) if len(gaps) else 0,
        np.std(gaps) / max(np.mean(gaps), 1.0) if len(gaps) else 0,
    ]
    grid = np.linspace(0, len(amp) - 1, 64)
    env = np.interp(grid, np.arange(len(amp)), amp)
    spec = abs(np.fft.rfft(amp - amp.mean(), n=1024))
    pulse = np.interp(np.linspace(0.5, 14, 48), np.linspace(0, 50, len(spec)), spec)
    valid = valid[span] & (amp > 0.12)
    # Never use the frequency of a consonant burst or a pause as a sung note.
    pitch = np.zeros(len(amp))
    if valid.sum() >= 6:
        values = np.log2(hz[span][valid])
        pitch[valid] = values - np.median(values)
    melody = np.interp(grid, np.arange(len(amp)), pitch * amp)
    jumps = []
    for lag in (5, 15, 30, 60):
        paired = valid[lag:] & valid[:-lag]
        change = (pitch[lag:] - pitch[:-lag])[paired]
        jumps.extend(
            [np.median(abs(change)), np.mean(change > 0.05) - np.mean(change < -0.05)]
            if len(change)
            else [0.0, 0.0]
        )
    spread = np.ptp(np.percentile(pitch[valid], [10, 90])) if valid.any() else 0.0
    return np.r_[stats, unit(env - env.mean()), unit(pulse), spread, jumps, unit(melody)].astype("f")


def relations(query, references):
    """Pair features for a shared scorer. The first seven use only timing."""
    q, r = query, references

    def difference(section):
        return -np.abs(q[:, None, section] - r[None, :, section])

    def cosine(section):
        return (q[:, section] @ r[:, section].T)[:, :, None]

    return np.concatenate(
        [
            difference(slice(0, 5)),
            cosine(slice(5, 69)),
            cosine(slice(69, 117)),
            difference(slice(117, 126)),
            cosine(slice(126, 190)),
        ],
        axis=2,
    )


def timing_features(wave, starts, window):
    """Keep every onset, even when the singer produces no measurable fundamental."""
    hz, energy, valid, _ = voice_track(wave)
    rows, reliability = [], []
    for start in starts:
        sl = slice(start // HOP, (start + window) // HOP + 1)
        rows.append(signature(hz[sl], energy[sl], valid[sl]))
        count = valid[sl].sum()
        fraction = count / max(1, (energy[sl] > 0.1).sum())
        reliability.append(min(1.0, fraction / 0.6) if count >= 6 else 0.0)
    return np.stack(rows), np.array(reliability)


def timing_scores(timing, reliability, model, selected):
    block = relations(timing, model["features"][selected])
    rhythm = block[:, :, :7] @ model["beats"]
    full = block @ model["weights"]
    return rhythm + reliability[:, None] * (full - rhythm)
