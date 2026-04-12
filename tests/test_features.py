import numpy as np

from mockingbird.audio import ensure_length, split_into_clips
from mockingbird.features import extract_feature_vector, mimic_augment
from mockingbird.sequence_features import recording_to_representation


def test_extract_feature_vector_is_finite():
    sr = 22_050
    seconds = 3.0
    timeline = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    synthetic = 0.5 * np.sin(2 * np.pi * 880 * timeline)
    features = extract_feature_vector(synthetic.astype(np.float32), sr=sr)

    assert features.ndim == 1
    assert features.size > 100
    assert np.isfinite(features).all()


def test_split_into_clips_handles_short_audio():
    short_audio = np.ones(4_000, dtype=np.float32)
    clips = split_into_clips(short_audio, sr=22_050)

    assert len(clips) == 1
    assert clips[0].shape == ensure_length(short_audio, sr=22_050).shape


def test_recording_representation_preserves_phrase_axis():
    sr = 22_050
    tone_a = 0.45 * np.sin(2 * np.pi * 880 * np.linspace(0, 0.4, int(sr * 0.4), endpoint=False))
    tone_b = 0.45 * np.sin(2 * np.pi * 1_320 * np.linspace(0, 0.35, int(sr * 0.35), endpoint=False))
    audio = np.concatenate(
        [
            tone_a.astype(np.float32),
            np.zeros(int(sr * 0.18), dtype=np.float32),
            tone_b.astype(np.float32),
        ]
    )

    representation = recording_to_representation(audio, sr=sr)

    assert representation.phrase_mels.ndim == 3
    assert representation.note_tokens.ndim == 3
    assert representation.phrase_features.ndim == 2
    assert representation.phrase_mask.any()
    assert representation.phrase_count >= 1


def test_mimic_augment_can_preserve_full_length():
    sr = 22_050
    audio = np.ones(int(sr * 5.0), dtype=np.float32) * 0.1

    augmented = mimic_augment(audio, sr=sr, rng=np.random.default_rng(0), target_seconds=None)

    assert augmented.ndim == 1
    assert augmented.size > int(sr * 3.5)
