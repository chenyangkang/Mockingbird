"""Signal controls, paired diagnostics and app integration for the timbre experiment."""

import csv
from io import BytesIO
import sys
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from mockingbird import timbre
from mockingbird.retrieval import RATE, read_audio
from mockingbird.rule_matcher import ROOT, INDEX, load_index, match

sys.path.insert(0, str(ROOT / "scripts/08_timbre"))
from speaker_check import shuffle_counts
from evaluate_timbre import pool


def phrase(f):
    t = np.arange(RATE // 4) / RATE
    return np.tile(np.hanning(len(t)) * np.sin(2 * np.pi * f * t), 4)


def test_profile_is_sensitive_to_colour_and_noise():
    x = phrase(330)
    low = timbre.profile(x)
    np.testing.assert_allclose(low, timbre.profile(x / 4), atol=1e-5)
    bright = timbre.profile(phrase(3200))
    noisy = timbre.profile(
        x + 0.4 * np.random.default_rng(13).normal(size=len(x)) * np.tile(np.hanning(RATE // 4), 4)
    )
    assert low[2, 0] > bright[2, 0] and low[2, 1] < bright[2, 1]
    assert noisy[1, 0] > low[1, 0] and noisy[1, 1] > low[1, 1]
    for bad in (np.zeros(RATE), np.full(RATE, np.nan), np.ones(10)):
        with pytest.raises(ValueError):
            timbre.profile(bad)


def test_calibration_is_centred_with_ties():
    profiles = np.arange(45).reshape(5, 3, 3) % 7
    profiles[1] = profiles[0]
    bank = timbre.calibrate(profiles, profiles, profiles)
    results = np.stack([timbre.compare(q, bank) for q in profiles])
    np.testing.assert_allclose(results.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(results[0], results[1])
    assert timbre.percentile(2, [1, 2, 2, 3]) == 0.5


def test_permutation_and_scoring():
    np.testing.assert_allclose(shuffle_counts(np.eye(3, dtype=int)), [2 / 6, 3 / 6, 0, 1 / 6])
    labels, score = pool(
        np.array(["a", "b", "b", "a"]),
        np.array([[0.8, -0.2], [0.2, 0.4], [0.6, 0.2], [1, 1]]),
        [True, True, True, False],
    )
    assert labels.tolist() == ["a", "b"]
    np.testing.assert_allclose(score, [[0.8, -0.2], [0.5, 0.35]])


def test_misaligned_index(tmp_path):
    path = tmp_path / "wrong.npz"
    np.savez(path, audio=["A", "B"])
    with pytest.raises(ValueError):
        timbre.extend({"audio": np.array(["B", "A"])}, path)


@pytest.mark.skipif(
    not (timbre.INDEX.is_file() and INDEX.is_file()), reason="Local timbre index required"
)
def test_modes_use_the_same_clip():
    from streamlit.testing.v1 import AppTest

    bank = load_index()
    expanded = timbre.extend(bank)
    assert "timbre" not in bank and np.isfinite(expanded["timbre"]).all()
    raw = BytesIO()
    sf.write(raw, phrase(185), RATE, format="WAV")
    with patch("streamlit.file_uploader", return_value=raw):
        app = AppTest.from_file(str(ROOT / "program_app.py"), default_timeout=30).run()
        for method, b in [("四项特征＋音色（实验）", expanded), ("直接比较四项声音特征", bank)]:
            app.selectbox[0].select(method).run()
            assert not app.exception and not app.warning
            app.radio[0].set_value("全部鸟种（197 种）").run()
            assert not app.exception and not app.warning
            found = [m.value for m in app.markdown if m.value.startswith("**")]
            first = next(match(read_audio(BytesIO(raw.getvalue())), b))
            assert len(found) == 5 and first["label"] in found[0]


@pytest.mark.skipif(not (timbre.INDEX.parent / "ranks.csv").is_file(), reason="No benchmark")
def test_first_application_result_matches_benchmark():
    with (timbre.INDEX.parent / "ranks.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["task"] == "birdvox")
    x = read_audio(ROOT / "data/00_setup/birdvox/imitation_001.wav")
    bank = timbre.extend(load_index())
    result = list(match(x, bank, exclude="33267"))
    assert all(r["group"] != "33267" and len(r["contributions"]) == 7 for r in result)
    assert result[0]["label"] == row["with_timbre_first"]
    assert result[int(row["with_timbre"]) - 1]["label"] == row["target"]
