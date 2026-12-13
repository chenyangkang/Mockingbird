"""Exercise the actual Streamlit prediction UI with a public audio file."""

from io import BytesIO
import csv
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not (ROOT / "data/02_retrieval/v1/metrics.json").exists(), reason="No public models")
def test_uploaded_imitation():
    raw = (ROOT / "data/00_setup/birdvox/imitation_001.wav").read_bytes()
    source = BytesIO(raw)
    source.type = "audio/wav"
    with patch("streamlit.file_uploader", return_value=source):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
        for name in ("Sound type", "Species", "Song examples"):
            app.radio[0].set_value(name).run()
            assert not app.exception
            assert not app.warning
            assert any(node.value == "Closest matches" for node in app.subheader)
            assert len(app.get("audio")) == (4 if name == "Sound type" else 6)
            if name == "Species":
                shortlist = ["Northern Cardinal", "Mourning Dove"]
                app.multiselect[0].set_value(shortlist).run()
                assert not app.exception
                assert len(app.get("audio")) == 3
                rows = [m.value for m in app.markdown if m.value.startswith("**")]
                assert all(any(label in row for row in rows) for label in shortlist)


@pytest.mark.skipif(
    not (ROOT / "data/02_retrieval/v1/public_examples.npz").exists(), reason="No examples"
)
def test_public_examples():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    app.radio[0].set_value("Sound type").run()
    assert len(app.selectbox[0].options) == 182
    app.selectbox[0].select_index(0).run()
    assert not app.exception and len(app.get("audio")) == 4
    app.radio[0].set_value("Species").run()
    assert len(app.selectbox[0].options) == 100
    app.selectbox[0].select_index(0).run()
    assert not app.exception and len(app.get("audio")) == 6
    folder = ROOT / "data/03_global_search/china_v1/model"
    sliding = ROOT / "data/04_sliding_search/v1"
    if (sliding / "predictions.csv").exists():
        with (sliding / "predictions.csv").open() as f:
            row = next(
                r
                for r in csv.DictReader(f)
                if r["method"] == "sliding" and r["kind"] == "human" and r["scope"] == "expanded"
            )
    elif (folder / "transfer.npz").exists():
        with (folder / "human_predictions.csv").open() as f:
            row = next(
                r for r in csv.DictReader(f) if r["method"] == "transfer" and r["scope"] == "expanded"
            )
    else:
        with (ROOT / "data/02_retrieval/v1/species_predictions.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if r["method"] == "combined")
    actual = [node.value for node in app.markdown if node.value.startswith("**")]
    assert len(actual) == 5
    assert all(s.endswith(label + "**") for s, label in zip(actual, row["matches"].split(" | ")))
    app.radio[0].set_value("Song examples").run()
    app.selectbox[0].select_index(0).run()
    assert not app.exception and len(app.get("audio")) == 6


@pytest.mark.skipif(
    not (ROOT / "data/03_global_search/china_v1/model/transfer.npz").exists(), reason="No regional set"
)
def test_practice():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    app.radio[0].set_value("Practice · 听声模仿").run()
    assert not app.exception
    assert app.selectbox[0].value == "白头鹎"
    assert len(app.selectbox[1].options) == 22
    assert len(app.get("audio")) == 1
    assert app.radio[1].value.startswith("Common birds")
    if (ROOT / "data/04_sliding_search/v1/playback.csv").exists():
        assert any("29.6 秒" in n.value and "19.2 秒" in n.value for n in app.caption)
        app.checkbox[0].check().run()
        assert not app.exception
        assert app.get("audio")[0].proto.start_time == 19
    source = BytesIO((ROOT / "data/00_setup/birdvox/imitation_001.wav").read_bytes())
    source.type = "audio/wav"
    with patch("streamlit.file_uploader", return_value=source):
        app.selectbox[0].set_value("灰喜鹊").run()
        assert not app.exception
        assert len(app.get("audio")) == 7
        assert any("practice bird" in n.value for n in app.caption)


@pytest.mark.skipif(
    not (ROOT / "data/04_sliding_search/v1/background.npz").exists(), reason="No timing fit"
)
def test_spoken_mode_and_long_upload():
    import numpy as np
    import soundfile as sf

    t = np.arange(3200) / 16000
    beats = [np.sin(2 * np.pi * f * t) * np.hanning(len(t)) for f in (160, 215, 175)]
    raw = BytesIO()
    sf.write(raw, np.concatenate([*beats, np.zeros(31 * 16000), *beats]), 16000, format="WAV")
    raw.type = "audio/wav"
    with patch("streamlit.file_uploader", return_value=raw):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
        app.radio[1].set_value("China selection · 中国鸟种").run()
        app.radio[2].set_value("voice").run()
        assert not app.warning and not app.exception
        assert any("按「字音 / 哼唱」" in c.value for c in app.caption)
        assert sum("匹配片段" in c.value for c in app.caption) == 5
        app.radio[2].set_value("rhythm").run()
        assert not app.warning and not app.exception
        assert any("按「只比节奏」" in c.value for c in app.caption)


@pytest.mark.skipif(
    not (ROOT / "data/04_sliding_search/v1/predictions.csv").exists(), reason="No benchmark"
)
def test_syllable_ranking_matches_evaluation():
    import sys
    import soundfile as sf

    sys.path.insert(0, str(ROOT / "scripts/04_sliding_search"))
    from queries import OUT, csv_rows, synthetic_input

    sample = next(
        r
        for r in csv_rows(OUT / "predictions.csv")
        if r["kind"] == "syllable"
        and r["method"] == "sliding"
        and r["scope"] == "practice_10"
        and r["truth"] == "Light-vented Bulbul"
    )
    info = next(r for r in csv_rows(OUT / "playback.csv") if r["sound"] == sample["query"])
    raw = BytesIO()
    sf.write(raw, synthetic_input(info, "syllable"), 16000, format="WAV", subtype="FLOAT")
    raw.type = "audio/wav"
    with patch("streamlit.file_uploader", return_value=raw):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
        app.radio[0].set_value("Practice · 听声模仿").run()
        assert not app.warning and not app.exception
        assert any("按「字音 / 哼唱」" in c.value for c in app.caption)
        actual = [n.value for n in app.markdown if n.value.startswith("**")]
        expected = sample["matches"].split(" | ")
        assert len(actual) == len(expected) == 5
        assert all(a.endswith(b + "**") for a, b in zip(actual, expected))
        # The selected practice target must not change the search order.
        app.selectbox[0].set_value("灰喜鹊").run()
        assert [n.value for n in app.markdown if n.value.startswith("**")] == actual
