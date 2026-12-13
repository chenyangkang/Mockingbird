"""Window order, voicing, and reference isolation."""

import csv
from pathlib import Path

import numpy as np
import pytest

from mockingbird.retrieval import RATE
from mockingbird.voice import voice_track, pitched_phrase, signature, timing_scores
from mockingbird.window_search import (
    WINDOW,
    HOP,
    starts,
    ordered_paths,
    load_sequence,
    prepare_search,
    analyze,
    search_sequence,
)
from mockingbird.transfer import COMMON

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/04_sliding_search/v1"
BASE = ROOT / "data/03_global_search/china_v1/model"
fitted = pytest.mark.skipif(not (OUT / "background.npz").exists(), reason="Local audio library required")


@pytest.mark.parametrize("length", [RATE, WINDOW, WINDOW + 1, WINDOW + HOP, 39 * RATE + 17, 120 * RATE])
def test_full_coverage(length):
    times = starts(length)
    assert times[0] == 0 and times[-1] == max(length - WINDOW, 0)
    assert np.all((np.diff(times) > 0) & (np.diff(times) <= HOP))


def test_sequence_advances_without_crossing_recordings():
    scores = np.array(
        [[4.0, 0.0, 0.0, 0.0, 0.0, 4.0], [0.0, 4.0, 0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 4.0, 4.0, 0.0, 0.0]]
    )
    best, first = ordered_paths(scores, np.repeat([0, 1], 3))
    assert best[2] == 4.0 and first[2] == 0
    assert best[3:].max() < best[2]
    assert np.all(first[3:] >= 3)
    # A high score on each side of a file boundary cannot become a single match.
    top, _ = ordered_paths(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1]))
    assert max(top) < 0.5


def syllables(base, harmonic):
    phase = 2 * np.pi * np.arange(4000) / RATE
    return np.hstack(
        [
            (np.sin(phase * f) + harmonic * np.sin(2 * phase * f)) * np.hanning(4000)
            for f in (base, base * 1.4, base * 0.9)
        ]
    ).astype("f")


def test_voice_register_and_consonants():
    low, high = syllables(130, 0.2), syllables(235, 0.7)
    tracks = []
    for wave in (low, high):
        hz, vol, mask, share = voice_track(wave)
        assert share > 0.85
        first = signature(hz, vol, mask)
        changed = hz.copy()
        changed[~mask] = 3500.0
        assert np.allclose(first, signature(changed, vol, mask))
        tracks.append(first[-64:])
        assert pitched_phrase(wave)[0] is not None
    assert tracks[0] @ tracks[1] > 0.95
    assert pitched_phrase(syllables(1400, 0))[0] is None
    assert pitched_phrase(np.zeros(RATE))[0] is None


def test_unvoiced_beats_ignore_pitch():
    hz, vol, mask, _ = voice_track(syllables(180, 0.5))
    a = signature(hz, vol, mask)
    b = signature(hz[::-1], vol, mask)
    refs = np.stack([a, b])
    model = dict(features=refs, weights=np.ones(17), beats=np.ones(7))
    scores = timing_scores(refs, np.zeros(2), model, np.arange(2))
    assert np.array_equal(scores[0], scores[1])
    assert timing_scores(refs, np.ones(2), model, np.arange(2))[0, 0] > scores[0, 0]


@fitted
def test_reference_and_fit_isolation():
    index = dict(np.load(BASE / "transfer.npz"))
    seq = load_sequence(OUT, BASE / "transfer.npz")
    ids = seq["train_ids"]
    assert all(index["corpus"][ids] == "multi")
    demo = np.load(ROOT / "data/02_retrieval/v1/public_examples.npz")
    assert not set(index["label"][ids]).intersection(demo["bird_label"])
    assert len(seq["features"]) == len(seq["owner"]) == 3083
    with (OUT / "playback.csv").open() as file:
        prompts = list(csv.DictReader(file))
    assert not set(seq["source"]).intersection(p["full"] for p in prompts)
    for idx in np.unique(seq["owner"]):
        assert np.array_equal(seq["starts"][seq["owner"] == idx], starts(seq["samples"][idx]))


@fitted
def test_hum_and_unpitched_route():
    from mockingbird.embeddings import BirdEncoder

    encoder = BirdEncoder()
    index = dict(np.load(BASE / "transfer.npz"))
    seq = load_sequence(OUT, BASE / "transfer.npz")
    wave = syllables(155, 0.2)
    common = set(index["label"][np.isin(index["zh"], COMMON)])
    hits = search_sequence(wave, RATE, index, seq, encoder, common)
    assert len(hits) == 5 and all(row["style"] == "voice" for row in hits)
    assert all(
        row["label"] in common and 0 <= row["start"] < row["end"] <= row["seconds"] for row in hits
    )
    bursts = np.random.default_rng(83).normal(size=len(wave)) * abs(wave)
    q = analyze(bursts, RATE, encoder)
    rhythm = prepare_search(bursts, q, index, encoder, style="voice")
    assert rhythm["style"] == "rhythm" and not np.any(rhythm["reliability"])
