"""Optional integration checks for the local research release."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts/02_retrieval"))
from catalog import DATA, OUT, birdvox, paired, sketch
from experiment import compute
from mockingbird.embeddings import BirdEncoder
from mockingbird.retrieval import classify_sound, read_audio, search, RATE


@pytest.mark.skipif(not (DATA/"birdvox/stimulus_100.wav").exists(), reason="BirdVox not installed")
def test_repeated_prompts():
    d = compute(birdvox(), BirdEncoder())
    assert len(d["queries"]) == 100
    assert len(d["refs"]) == len(set(x["group"] for x in d["refs"])) == 93
    assert len(set(d["speakers"])) == 1
    labels = [d["refs"][i]["label"] for i in d["targets"]]
    assert len(set(labels)) == 10 and all(labels.count(label) == 10 for label in labels)


@pytest.mark.skipif(not (OUT/"metrics.json").exists(), reason="Public experiment not fitted")
def test_recording_and_label_prompts():
    sk = sketch()
    assert len(sk["queries"]) == 213 and sk["paired"].sum() == 142
    assert len(set(q.name for q in paired("vis")["queries"])) == 187
    assert len(set(q.name for q in paired("fg")["queries"])) == 244


@pytest.mark.skipif(not (OUT/"metrics.json").exists(), reason="Public experiment not fitted")
def test_persisted_matcher():
    encoder = BirdEncoder()
    x = read_audio(birdvox()["queries"][0])
    with np.load(OUT/"reference_index.npz") as index, np.load(OUT/"sound_model.npz") as model:
        expected = set(classify_sound(x, RATE, model, encoder))
        assert len(expected) == 11
        assert set(index["label"][index["gallery"] == "sounds"]) == expected
        assert all((ROOT/f).exists() for f in index["audio"])
        species, counts = np.unique(index["label"][index["gallery"]=="species"], return_counts=True)
        assert len(species) == 134 and np.all(counts == 4)
        for key in ("species", "songs", "sounds"):
            found = search(x, RATE, index, key, encoder=encoder)
            assert len(set(r["label"] for r in found)) == 5
