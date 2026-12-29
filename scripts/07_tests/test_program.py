"""Acceptance tests for the independent rule matcher."""

import csv
from io import BytesIO
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from mockingbird.phrase_program import Bank, align
from mockingbird.rule_matcher import INDEX, KEYS, load_index, match
from mockingbird.retrieval import RATE, read_audio
from mockingbird.sound_rules import order, traits, votes, stack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_program_search"))
from discover import candidates
from select_features import measure

ROOT = Path(__file__).resolve().parents[2]


def phrase(freq):
    t = np.arange(3600) / RATE
    return np.hstack([np.hanning(len(t)) * np.sin(2 * np.pi * t * freq * k) for k in (1, 0.85, 1.35, 1)])


def test_rule_expressions():
    rules = list(candidates())
    assert len(rules) == len(set(rules)) == 945
    with pytest.raises(ValueError):
        traits(np.zeros(RATE), True)
    descriptors = [traits(phrase(f), True) for f in (140, 240)]
    similarities = votes(descriptors[0], stack(descriptors), KEYS)
    assert np.isfinite(similarities).all()
    assert similarities[0].min() > 0.999
    assert similarities[1].mean() > 0.85


def test_ranking_uses_different_source():
    values = np.array([0.9, 0.4, 0.3, 0.5])
    labels = np.array(["A", "A", "B", "B"])
    allowed = np.array([False, True, True, True])
    assert order(values, labels, allowed).tolist() == [3, 1]
    with pytest.raises(ValueError):
        order(values, labels, np.zeros(4, bool))
    # Scores can be negative after correcting for unrelated imitations.
    scores = np.array([[1.0], [-0.8], [-0.6], [-0.5]])
    cases = [(np.repeat(scores, 14, axis=1), allowed, "B")]
    rr, _ = measure(cases, labels, [("pulse",)])
    assert rr.tolist() == [1.0]


def test_different_programs_follow_their_own_recording():
    bank = Bank(
        np.ones((4, 1)), np.arange(4), np.array([0, 0, 1, 1]), np.array(["A", "B"]), np.array(["x", "y"])
    )
    test = np.array([[[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 1, 0], [0, 0, 0, 1]]], dtype="f")
    pooled, _, first = align(test, bank)
    assert list(pooled.argmax(1)) == [0, 1]
    assert first[0, 1] == 0 and first[1, 3] == 2


@pytest.mark.skipif(not INDEX.is_file(), reason="No program index")
def test_public_rule_index():
    bank = load_index()
    assert len(bank["label"]) == 763 and len(set(bank["label"])) == 197
    assert all((ROOT / file).is_file() for file in bank["audio"])
    assert np.isfinite(bank["bias"]).all()
    assert bank["bias"].shape == (763, 4)
    wave = read_audio(ROOT / "data/00_setup/birdvox/imitation_001.wav")
    results = list(match(wave, bank, exclude="33267"))
    assert len(results) == 197 and all(r["group"] != "33267" for r in results)
    assert len(set(r["label"] for r in results)) == 197
    assert list(match(wave, bank, exclude="33267")) == results
    path = INDEX.parent / "predictions.csv"
    if path.exists():
        with path.open() as f:
            expected = next(r for r in csv.DictReader(f) if r["query"] == "imitation_001.wav")
        assert [r["label"] for r in results[:5]] == expected["matches"].split(" | ")


@pytest.mark.skipif(not INDEX.is_file(), reason="No program index")
def test_standalone_page():
    from streamlit.testing.v1 import AppTest

    raw = BytesIO()
    sf.write(raw, phrase(175), RATE, format="WAV")
    raw.type = "audio/wav"
    with patch("streamlit.file_uploader", return_value=raw):
        app = AppTest.from_file(str(ROOT / "program_app.py"), default_timeout=30).run()
        assert not app.exception and not app.warning
        assert len([m for m in app.markdown if m.value.startswith("**")]) == 5
        assert len(app.radio[0].options) == 3
        app.radio[0].set_value("全部鸟种（197 种）").run()
        assert not app.exception and not app.warning
        assert len(app.get("audio")) >= 5
