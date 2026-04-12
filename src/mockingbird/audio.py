from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
from typing import BinaryIO

from mockingbird.config import (
    ARTIFACTS_DIR,
    CLIP_HOP_SECONDS,
    CLIP_SECONDS,
    HOP_LENGTH,
    MIN_ACTIVE_SECONDS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)

_CACHE_ROOT = ARTIFACTS_DIR.parent / ".cache"
_MPL_CACHE = _CACHE_ROOT / "matplotlib"
_FONTCONFIG_CACHE = _CACHE_ROOT / "fontconfig"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
_FONTCONFIG_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def load_audio(source: str | Path | bytes | BinaryIO, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    if isinstance(source, (str, Path)):
        audio, sr = librosa.load(source, sr=sample_rate, mono=True)
        return np.asarray(audio, dtype=np.float32), sr

    if isinstance(source, bytes):
        buffer = BytesIO(source)
        audio, sr = librosa.load(buffer, sr=sample_rate, mono=True)
        return np.asarray(audio, dtype=np.float32), sr

    if hasattr(source, "seek"):
        source.seek(0)
        audio, sr = librosa.load(source, sr=sample_rate, mono=True)
        return np.asarray(audio, dtype=np.float32), sr

    raise TypeError(f"Unsupported audio source: {type(source)!r}")


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak == 0.0:
        return audio
    return audio / peak


def trim_and_normalize(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return audio
    trimmed, _ = librosa.effects.trim(audio, top_db=24)
    if trimmed.size == 0:
        trimmed = audio
    return peak_normalize(trimmed)


def ensure_length(audio: np.ndarray, target_seconds: float = CLIP_SECONDS, sr: int = SAMPLE_RATE) -> np.ndarray:
    target_samples = int(target_seconds * sr)
    if audio.size >= target_samples:
        return np.asarray(audio[:target_samples], dtype=np.float32)
    padding = target_samples - audio.size
    return np.pad(np.asarray(audio, dtype=np.float32), (0, padding))


def split_into_clips(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    clip_seconds: float = CLIP_SECONDS,
    hop_seconds: float = CLIP_HOP_SECONDS,
    min_active_seconds: float = MIN_ACTIVE_SECONDS,
) -> list[np.ndarray]:
    cleaned = trim_and_normalize(audio, sr=sr)
    clip_samples = int(clip_seconds * sr)
    hop_samples = max(1, int(hop_seconds * sr))

    if cleaned.size <= clip_samples:
        return [ensure_length(cleaned, target_seconds=clip_seconds, sr=sr)]

    clips: list[np.ndarray] = []
    for start in range(0, cleaned.size - clip_samples + 1, hop_samples):
        clip = cleaned[start : start + clip_samples]
        active = float(np.mean(np.abs(clip) > 0.015)) * clip_seconds
        if active >= min_active_seconds:
            clips.append(ensure_length(clip, target_seconds=clip_seconds, sr=sr))

    if not clips:
        return [ensure_length(cleaned[:clip_samples], target_seconds=clip_seconds, sr=sr)]
    return clips


def log_mel_spectrogram(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=np.asarray(audio, dtype=np.float32),
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max)


def build_waveform_figure(audio: np.ndarray, sr: int = SAMPLE_RATE) -> plt.Figure:
    duration = np.arange(audio.size) / sr
    figure, axis = plt.subplots(figsize=(10, 2.4))
    axis.plot(duration, audio, color="#35524A", linewidth=1.2)
    axis.set_title("Waveform", fontsize=12)
    axis.set_xlabel("Seconds")
    axis.set_ylabel("Amplitude")
    axis.set_facecolor("#F7F3E9")
    figure.patch.set_facecolor("#F7F3E9")
    figure.tight_layout()
    return figure


def build_spectrogram_figure(audio: np.ndarray, sr: int = SAMPLE_RATE) -> plt.Figure:
    spec = log_mel_spectrogram(audio, sr=sr)
    figure, axis = plt.subplots(figsize=(10, 3.2))
    image = librosa.display.specshow(
        spec,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=axis,
    )
    axis.set_title("Log-Mel Spectrogram", fontsize=12)
    figure.colorbar(image, ax=axis, format="%+2.0f dB")
    figure.patch.set_facecolor("#F7F3E9")
    figure.tight_layout()
    return figure
