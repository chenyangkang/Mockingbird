"""Create acoustic proxies for independent reference calibration and stress tests."""

import numpy as np
from scipy import signal, ndimage
from mockingbird.retrieval import RATE


def voiced_proxy(x, seed, syllables):
    """Use synthetic harmonics, a variable register, imperfect pitch and variable timing."""
    rng = np.random.default_rng(seed)
    f, t, spectrum = signal.stft(x, fs=RATE, nperseg=640, noverlap=480, nfft=1024)
    mag = np.abs(spectrum[16:460])
    loud = ndimage.gaussian_filter1d(np.max(mag, axis=0), 2)
    loud /= loud.max() + 1e-10
    active = loud > 0.11
    peak = ndimage.median_filter(np.log2(f[16 + mag.argmax(0)]), 5)
    relative = np.clip(peak - np.median(peak[active]), -0.9, 0.9)
    # Smooth over fast trills, compress the pitch range, and change tempo.
    relative = ndimage.gaussian_filter1d(relative, 3.5) * rng.uniform(0.32, 0.62)
    relative += ndimage.gaussian_filter1d(rng.normal(0, 0.12, len(t)), 5)
    hz = rng.uniform(125, 240) * 2**relative
    beats = ndimage.gaussian_filter1d(np.maximum(loud - 0.075, 0) ** 0.62, 1.6)
    time = np.linspace(0, t[-1], int(len(x) * rng.uniform(0.98, 1.42)))
    phase = 2 * np.pi * np.cumsum(np.interp(time, t, hz)) / RATE
    amp = np.interp(time, t, beats)
    if syllables:
        # Formant peaks, aperiodic consonant-like bursts at onsets and a random vowel per performance.
        source = signal.sawtooth(phase, width=0.15)
        voice = np.zeros_like(phase)
        for freq in (rng.uniform(340, 800), rng.uniform(900, 2400), rng.uniform(2600, 3300)):
            b, a = signal.iirpeak(freq, Q=6, fs=RATE)
            voice += signal.lfilter(b, a, source)
        attack = np.maximum(0, amp - np.roll(amp, 640))
        attack[:640] = 0
        y = amp * voice + 0.16 * attack * rng.normal(size=len(time))
    else:
        y = amp * (np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase))
    return np.asarray(y / (np.max(abs(y)) + 1e-8), dtype="f")
