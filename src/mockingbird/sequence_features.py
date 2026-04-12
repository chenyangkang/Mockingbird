from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy import signal

from mockingbird.audio import log_mel_spectrogram, trim_and_normalize
from mockingbird.config import (
    HOP_LENGTH,
    MAX_PHRASES,
    MAX_MEL_FRAMES,
    MAX_NOTE_TOKENS,
    N_MELS,
    N_FFT,
    NOTE_FEATURE_DIM,
    PHRASE_FEATURE_DIM,
    PHRASE_MAX_SECONDS,
    PHRASE_MERGE_GAP_SECONDS,
    PHRASE_MIN_SECONDS,
    SAMPLE_RATE,
    SEED,
)
from mockingbird.features import mimic_augment


@dataclass
class PhraseRepresentation:
    mel: np.ndarray
    note_tokens: np.ndarray
    note_mask: np.ndarray
    duration_seconds: float


@dataclass
class PhraseSegment:
    audio: np.ndarray
    start_sample: int
    end_sample: int
    gap_before_seconds: float


@dataclass
class RecordingRepresentation:
    phrase_mels: np.ndarray
    note_tokens: np.ndarray
    note_mask: np.ndarray
    phrase_features: np.ndarray
    phrase_mask: np.ndarray
    phrase_count: int
    duration_seconds: float


def split_into_phrases(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_seconds: float = PHRASE_MIN_SECONDS,
    max_seconds: float = PHRASE_MAX_SECONDS,
    merge_gap_seconds: float = PHRASE_MERGE_GAP_SECONDS,
) -> list[np.ndarray]:
    return [
        segment.audio
        for segment in segment_recording(
            audio,
            sr=sr,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            merge_gap_seconds=merge_gap_seconds,
        )
    ]


def segment_recording(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_seconds: float = PHRASE_MIN_SECONDS,
    max_seconds: float = PHRASE_MAX_SECONDS,
    merge_gap_seconds: float = PHRASE_MERGE_GAP_SECONDS,
) -> list[PhraseSegment]:
    cleaned = trim_and_normalize(audio, sr=sr)
    if cleaned.size == 0:
        return []

    intervals = librosa.effects.split(cleaned, top_db=28, frame_length=N_FFT, hop_length=HOP_LENGTH)
    if intervals.size == 0:
        return [
            PhraseSegment(
                audio=_trim_phrase_length(cleaned, sr=sr, max_seconds=max_seconds),
                start_sample=0,
                end_sample=int(cleaned.size),
                gap_before_seconds=0.0,
            )
        ]

    merged = _merge_intervals(intervals, gap_samples=int(merge_gap_seconds * sr))
    segments: list[PhraseSegment] = []
    previous_end = None
    for start, end in merged:
        phrase = cleaned[start:end]
        duration = phrase.size / sr
        if duration < min_seconds:
            continue
        gap_before = 0.0 if previous_end is None else max(0.0, (start - previous_end) / sr)
        segments.append(
            PhraseSegment(
                audio=_trim_phrase_length(phrase, sr=sr, max_seconds=max_seconds),
                start_sample=int(start),
                end_sample=int(end),
                gap_before_seconds=float(gap_before),
            )
        )
        previous_end = int(end)

    if not segments:
        return [
            PhraseSegment(
                audio=_trim_phrase_length(cleaned, sr=sr, max_seconds=max_seconds),
                start_sample=0,
                end_sample=int(cleaned.size),
                gap_before_seconds=0.0,
            )
        ]
    return segments


def phrase_to_representation(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_frames: int = MAX_MEL_FRAMES,
    max_notes: int = MAX_NOTE_TOKENS,
) -> PhraseRepresentation:
    cleaned = trim_and_normalize(audio, sr=sr)
    mel = log_mel_spectrogram(cleaned, sr=sr).T
    mel = _resample_time_axis(mel, target_steps=max_frames)
    mel = _zscore(mel)

    note_tokens, note_mask = extract_note_tokens(cleaned, sr=sr, max_notes=max_notes)
    return PhraseRepresentation(
        mel=mel.astype(np.float32),
        note_tokens=note_tokens.astype(np.float32),
        note_mask=note_mask.astype(np.bool_),
        duration_seconds=float(cleaned.size / sr) if cleaned.size else 0.0,
    )


def recording_to_representation(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_phrases: int = MAX_PHRASES,
    max_frames: int = MAX_MEL_FRAMES,
    max_notes: int = MAX_NOTE_TOKENS,
) -> RecordingRepresentation:
    cleaned = trim_and_normalize(audio, sr=sr)
    total_duration = float(cleaned.size / sr) if cleaned.size else 0.0
    segments = _select_phrase_segments(segment_recording(cleaned, sr=sr), max_phrases=max_phrases)

    phrase_mels = np.zeros((max_phrases, max_frames, N_MELS), dtype=np.float32)
    note_tokens = np.zeros((max_phrases, max_notes, NOTE_FEATURE_DIM), dtype=np.float32)
    note_mask = np.zeros((max_phrases, max_notes), dtype=np.bool_)
    phrase_features = np.zeros((max_phrases, PHRASE_FEATURE_DIM), dtype=np.float32)
    phrase_mask = np.zeros(max_phrases, dtype=np.bool_)

    total_samples = max(1, cleaned.size)
    total_seconds = max(total_duration, 1e-6)
    for index, segment in enumerate(segments[:max_phrases]):
        phrase = phrase_to_representation(segment.audio, sr=sr, max_frames=max_frames, max_notes=max_notes)
        phrase_mels[index] = phrase.mel
        note_tokens[index] = phrase.note_tokens
        note_mask[index] = phrase.note_mask
        phrase_features[index] = np.array(
            [
                phrase.duration_seconds / total_seconds,
                segment.gap_before_seconds / total_seconds,
                segment.start_sample / total_samples,
            ],
            dtype=np.float32,
        )
        phrase_mask[index] = True

    return RecordingRepresentation(
        phrase_mels=phrase_mels,
        note_tokens=note_tokens,
        note_mask=note_mask,
        phrase_features=phrase_features,
        phrase_mask=phrase_mask,
        phrase_count=len(segments[:max_phrases]),
        duration_seconds=total_duration,
    )


def extract_note_tokens(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_notes: int = MAX_NOTE_TOKENS,
) -> tuple[np.ndarray, np.ndarray]:
    if audio.size == 0:
        return np.zeros((max_notes, NOTE_FEATURE_DIM), dtype=np.float32), np.zeros(max_notes, dtype=np.bool_)

    fmin = librosa.note_to_hz("C2")
    fmax = librosa.note_to_hz("C7")
    try:
        f0, voiced_flag, _ = librosa.pyin(
            audio,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=N_FFT,
            hop_length=HOP_LENGTH,
        )
    except Exception:
        f0 = np.full(max(1, audio.size // HOP_LENGTH), np.nan, dtype=np.float32)
        voiced_flag = np.zeros_like(f0, dtype=bool)

    rms = librosa.feature.rms(y=audio, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=HOP_LENGTH)
    frame_count = min(len(f0), len(rms), len(onset_env))
    f0 = f0[:frame_count]
    voiced_flag = voiced_flag[:frame_count]
    rms = rms[:frame_count]
    onset_env = onset_env[:frame_count]

    regions = _voiced_regions(voiced_flag)
    if not regions:
        token = np.array(
            [
                0.0,
                0.0,
                float(audio.size / sr),
                0.0,
                float(np.mean(rms)) if rms.size else 0.0,
                0.0,
                float(np.max(onset_env)) if onset_env.size else 0.0,
            ],
            dtype=np.float32,
        )
        tokens = np.zeros((max_notes, NOTE_FEATURE_DIM), dtype=np.float32)
        mask = np.zeros(max_notes, dtype=np.bool_)
        tokens[0] = token
        mask[0] = True
        return tokens, mask

    raw_tokens: list[np.ndarray] = []
    median_sequence_pitch = _sequence_reference_pitch(f0, voiced_flag)
    prev_pitch = None
    prev_end = 0
    for start, end in regions:
        voiced = f0[start:end]
        voiced = voiced[np.isfinite(voiced)]
        if voiced.size == 0:
            continue
        pitch_midi = librosa.hz_to_midi(np.median(voiced))
        interval = 0.0 if prev_pitch is None else pitch_midi - prev_pitch
        rel_pitch = pitch_midi - median_sequence_pitch
        duration_seconds = (end - start) * HOP_LENGTH / sr
        gap_seconds = max(0.0, (start - prev_end) * HOP_LENGTH / sr)
        mean_energy = float(np.mean(rms[start:end])) if end > start else 0.0
        pitch_std = float(np.std(librosa.hz_to_midi(voiced)))
        onset_peak = float(np.max(onset_env[max(0, start - 1) : end])) if end > start else 0.0
        raw_tokens.append(
            np.array(
                [rel_pitch, interval, duration_seconds, gap_seconds, mean_energy, pitch_std, onset_peak],
                dtype=np.float32,
            )
        )
        prev_pitch = pitch_midi
        prev_end = end

    if not raw_tokens:
        return np.zeros((max_notes, NOTE_FEATURE_DIM), dtype=np.float32), np.zeros(max_notes, dtype=np.bool_)

    token_matrix = np.vstack(raw_tokens)
    token_matrix = _resample_token_axis(token_matrix, max_notes=max_notes)
    mask = np.zeros(max_notes, dtype=np.bool_)
    mask[: min(len(raw_tokens), max_notes)] = True
    return token_matrix, mask


def make_phrase_examples(
    audio: np.ndarray,
    label: str,
    source: str,
    sr: int = SAMPLE_RATE,
    augmentations: int = 0,
    seed: int = SEED,
) -> list[dict]:
    phrases = split_into_phrases(audio, sr=sr)
    rng = np.random.default_rng(seed)
    examples: list[dict] = []
    for phrase in phrases:
        representation = phrase_to_representation(phrase, sr=sr)
        examples.append(
            {
                "label": label,
                "source": source,
                "mel": representation.mel,
                "note_tokens": representation.note_tokens,
                "note_mask": representation.note_mask,
                "duration_seconds": representation.duration_seconds,
            }
        )
        for _ in range(max(0, augmentations)):
            augmented = mimic_augment(phrase, sr=sr, rng=rng, target_seconds=None)
            rep_aug = phrase_to_representation(augmented, sr=sr)
            examples.append(
                {
                    "label": label,
                    "source": source,
                    "mel": rep_aug.mel,
                    "note_tokens": rep_aug.note_tokens,
                    "note_mask": rep_aug.note_mask,
                    "duration_seconds": rep_aug.duration_seconds,
                }
            )
    return examples


def make_recording_examples(
    audio: np.ndarray,
    label: str,
    source: str,
    sr: int = SAMPLE_RATE,
    augmentations: int = 0,
    seed: int = SEED,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    variants = [trim_and_normalize(audio, sr=sr)]
    for _ in range(max(0, augmentations)):
        variants.append(mimic_augment(audio, sr=sr, rng=rng, target_seconds=None))

    examples: list[dict] = []
    for variant in variants:
        representation = recording_to_representation(variant, sr=sr)
        examples.append(
            {
                "label": label,
                "source": source,
                "phrase_mels": representation.phrase_mels,
                "note_tokens": representation.note_tokens,
                "note_mask": representation.note_mask,
                "phrase_features": representation.phrase_features,
                "phrase_mask": representation.phrase_mask,
                "phrase_count": representation.phrase_count,
                "duration_seconds": representation.duration_seconds,
            }
        )
    return examples


def _merge_intervals(intervals: np.ndarray, gap_samples: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    current_start, current_end = map(int, intervals[0])
    for start, end in intervals[1:]:
        start = int(start)
        end = int(end)
        if start - current_end <= gap_samples:
            current_end = end
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    merged.append((current_start, current_end))
    return merged


def _select_phrase_segments(segments: list[PhraseSegment], max_phrases: int) -> list[PhraseSegment]:
    if len(segments) <= max_phrases:
        return segments

    selected: list[PhraseSegment] = []
    for group in np.array_split(np.arange(len(segments)), max_phrases):
        if group.size == 0:
            continue
        midpoint = int(group[group.size // 2])
        selected.append(segments[midpoint])
    return selected


def _trim_phrase_length(audio: np.ndarray, sr: int, max_seconds: float) -> np.ndarray:
    max_samples = int(max_seconds * sr)
    if audio.size <= max_samples:
        return audio.astype(np.float32)
    return signal.resample(audio, max_samples).astype(np.float32)


def _resample_time_axis(values: np.ndarray, target_steps: int) -> np.ndarray:
    if values.shape[0] == 0:
        return np.zeros((target_steps, values.shape[1]), dtype=np.float32)
    if values.shape[0] == target_steps:
        return values.astype(np.float32)
    return signal.resample(values, target_steps, axis=0).astype(np.float32)


def _resample_token_axis(values: np.ndarray, max_notes: int) -> np.ndarray:
    if values.shape[0] >= max_notes:
        indices = np.linspace(0, values.shape[0] - 1, max_notes).round().astype(int)
        return values[indices]
    padded = np.zeros((max_notes, values.shape[1]), dtype=np.float32)
    padded[: values.shape[0]] = values
    return padded


def _zscore(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    return (values - mean) / (std + 1e-6)


def _voiced_regions(voiced_flag: np.ndarray) -> list[tuple[int, int]]:
    if voiced_flag.size == 0:
        return []
    regions: list[tuple[int, int]] = []
    start = None
    for index, flag in enumerate(voiced_flag):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= 2:
                regions.append((start, index))
            start = None
    if start is not None and voiced_flag.size - start >= 2:
        regions.append((start, voiced_flag.size))
    return regions


def _sequence_reference_pitch(f0: np.ndarray, voiced_flag: np.ndarray) -> float:
    voiced = f0[np.logical_and(voiced_flag, np.isfinite(f0))]
    if voiced.size == 0:
        return 0.0
    return float(librosa.hz_to_midi(np.median(voiced)))
