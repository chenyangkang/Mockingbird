from __future__ import annotations

import numpy as np
import librosa
from scipy import signal

from mockingbird.audio import ensure_length, log_mel_spectrogram, peak_normalize, trim_and_normalize
from mockingbird.config import CLIP_SECONDS, HOP_LENGTH, N_FFT, N_MFCC, SAMPLE_RATE


def _bandpass(audio: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyquist = sr / 2.0
    low = max(10.0, min(low_hz, nyquist - 20.0)) / nyquist
    high = max(low + 0.01, min(high_hz, nyquist - 10.0)) / nyquist
    b, a = signal.butter(4, [low, high], btype="band")
    return signal.filtfilt(b, a, audio).astype(np.float32)


def mimic_augment(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
    target_seconds: float | None = CLIP_SECONDS,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    augmented = np.asarray(audio, dtype=np.float32)
    if augmented.size == 0:
        return augmented

    stretch = float(rng.uniform(0.9, 1.1))
    if abs(stretch - 1.0) > 0.02:
        augmented = librosa.effects.time_stretch(augmented, rate=stretch)

    shift_steps = float(rng.uniform(-3.0, 3.0))
    augmented = librosa.effects.pitch_shift(augmented, sr=sr, n_steps=shift_steps)

    low_hz = float(rng.uniform(400.0, 1_200.0))
    high_hz = float(rng.uniform(2_500.0, 6_500.0))
    augmented = _bandpass(augmented, sr=sr, low_hz=low_hz, high_hz=high_hz)

    noise_scale = float(rng.uniform(0.002, 0.01))
    augmented = augmented + rng.normal(0.0, noise_scale, size=augmented.shape).astype(np.float32)
    augmented = trim_and_normalize(augmented, sr=sr)
    if target_seconds is None:
        return augmented
    return ensure_length(augmented, target_seconds=target_seconds, sr=sr)


def extract_feature_vector(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    clip = ensure_length(trim_and_normalize(audio, sr=sr), target_seconds=CLIP_SECONDS, sr=sr)
    log_mel = log_mel_spectrogram(clip, sr=sr)
    mfcc = librosa.feature.mfcc(
        y=clip,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    delta = librosa.feature.delta(mfcc)
    spectral_centroid = librosa.feature.spectral_centroid(y=clip, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=clip, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=clip, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    spectral_flatness = librosa.feature.spectral_flatness(y=clip, n_fft=N_FFT, hop_length=HOP_LENGTH)
    zero_crossing = librosa.feature.zero_crossing_rate(clip, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=clip, hop_length=HOP_LENGTH)
    onset_env = librosa.onset.onset_strength(y=clip, sr=sr, hop_length=HOP_LENGTH)
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=HOP_LENGTH)

    stft = np.abs(librosa.stft(clip, n_fft=N_FFT, hop_length=HOP_LENGTH))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    dominant_indices = np.argmax(stft, axis=0)
    dominant_freqs = freqs[dominant_indices]

    feature_blocks = [
        np.mean(log_mel, axis=1),
        np.std(log_mel, axis=1),
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.std(delta, axis=1),
        _summary_stats(spectral_centroid),
        _summary_stats(spectral_bandwidth),
        _summary_stats(spectral_rolloff),
        _summary_stats(spectral_flatness),
        _summary_stats(zero_crossing),
        _summary_stats(rms),
        _summary_stats(dominant_freqs),
        np.array([float(np.mean(tempo))], dtype=np.float32),
    ]
    features = np.concatenate([np.ravel(block).astype(np.float32) for block in feature_blocks])
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _summary_stats(values: np.ndarray) -> np.ndarray:
    flat = np.ravel(values).astype(np.float32)
    if flat.size == 0:
        return np.zeros(5, dtype=np.float32)
    return np.array(
        [
            float(np.mean(flat)),
            float(np.std(flat)),
            float(np.min(flat)),
            float(np.max(flat)),
            float(np.median(flat)),
        ],
        dtype=np.float32,
    )
