"""Checks for bird-only development and the user-facing imitation search."""

import csv
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from mockingbird import imitation as m
from mockingbird.retrieval import RATE, read_audio
from mockingbird.rule_matcher import INDEX as FOUR


def test_simplification_and_missing_pitch():
    notes = np.array(
        [
            [0.0, 0.05, 0.48, 9.0, 0.11, 1.0],
            [0.08, 0.08, 0.9, 9.3, 0.0, 1.0],
            [0.36, 0.12, 0.41, 9.0, -0.14, 1.0],
        ]
    )
    fine, merged, accents, repeated = m.performances(notes)
    assert list(map(len, (fine, merged, accents, repeated))) == [3, 2, 1, 4]
    assert merged[0, 2] == 0.9 and np.all(np.diff(repeated[:, 0]) > 0)
    shifted = notes.copy()
    shifted[:, 3] += 2.5
    np.testing.assert_allclose(m.describe_notes(shifted), m.describe_notes(notes), atol=1e-6)
    noise = notes.copy()
    noise[:, 5] = 0
    result = m.similarities(m.describe_notes(noise), m.describe_notes(notes)[None])[0]
    np.testing.assert_allclose(result, [1, 1, 1, 1, 0.5, 0.5])


def test_full_length_and_invalid_audio():
    for x in (np.zeros(RATE), np.full(RATE, np.nan), np.ones(8)):
        with pytest.raises(ValueError):
            list(m.phrases(x, imitation=True))
    wave = np.sin(2 * np.pi * 370 * np.arange(7 * RATE) / RATE)
    starts = [t for t, _ in m.phrases(wave)]
    assert starts == [0, 3 * RATE // 2, 3 * RATE, 4 * RATE]


@pytest.mark.skipif(not m.INDEX.exists(), reason="No local bird library")
def test_bird_only_index():
    bank = m.load()
    assert np.isfinite(bank["patterns"]).all()
    assert len(bank["patterns"]) == len(bank["starts"]) * len(m.STYLES)
    assert len(set(bank["label"])) == 197
    assert all(
        (m.ROOT / p).is_file()
        and not (m.ROOT / p).name.startswith("imitation_")
        and "/05_program_search/" not in p
        for p in bank["audio"]
    )
    assert np.all(bank["starts"] < bank["samples"][bank["owner"]])


@pytest.mark.skipif(not (m.FOLDER / "predictions.csv").exists(), reason="No local benchmark")
def test_same_source_excluded():
    bank = m.load()
    x = read_audio(m.ROOT / "data/00_setup/birdvox/imitation_001.wav")
    results = list(m.rank(x, bank, exclude="33267"))
    assert len(set(r["label"] for r in results)) == len(results) == 197
    assert all(r["group"] != "33267" and 0 <= r["start"] < r["end"] for r in results)
    with (m.FOLDER / "predictions.csv").open() as f:
        expected = next(r for r in csv.DictReader(f) if r["query"] == "imitation_001.wav")
    assert [r["label"] for r in results[:5]] == expected["matches"].split(" | ")


@pytest.mark.skipif(not m.INDEX.exists(), reason="No local bird library")
def test_program_page():
    from streamlit.testing.v1 import AppTest

    t = np.arange(RATE // 5) / RATE
    raw = BytesIO()
    x = np.hstack([np.hanning(len(t)) * np.sin(2 * np.pi * f * t) for f in (175, 220, 170, 185)])
    sf.write(raw, x, RATE, format="WAV")
    with patch("streamlit.file_uploader", return_value=raw):
        app = AppTest.from_file(str(m.ROOT / "program_app.py"), default_timeout=30).run()
        assert not app.exception and not app.warning
        assert sum("相似片段" in item.value for item in app.caption) == 5
        if FOUR.exists():
            app.selectbox[0].select("直接比较四项声音特征").run()
            assert not app.exception and not app.warning
            assert sum("对照" in item.value for item in app.caption) == 5


def test_within_speaker_comparison(monkeypatch):

    monkeypatch.syspath_prepend(str(m.ROOT / "scripts/06_imitation_mechanism"))
    import cues

    # One prompt occurs twice, but the negative set contains distinct prompts only.
    values = {"a": 1, "b": 2, "c": 3, "other": 2}

    def fake(path, human):
        n = values[path]
        return m.describe_notes(np.array([[i * 0.3, 0.2, 0.8, 0.2, 0.1, 1.0] for i in range(n)]))

    monkeypatch.setattr(cues, "whole", fake)
    items = [
        dict(corpus="birdvox", participant="one", target=p, label="A" if p != "c" else "B", audio=p)
        for p in "aabc"
    ]
    items.append(dict(corpus="birdvox", participant="two", target="other", label="B", audio="other"))
    table = {(r["corpus"], r["term"]): r for r in cues.compare(items)}
    exact = table["birdvox_exact", "count"]
    assert exact["speakers"] == 1 and exact["queries"] == 3 and exact["win_rate"] == 1
    assert table["birdvox", "count"]["queries"] == 4
    assert table["birdvox", "accent"]["win_rate"] == 0.5
    assert table["birdvox_other_recording", "count"]["win_rate"] < 1
