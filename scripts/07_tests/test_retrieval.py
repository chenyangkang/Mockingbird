from pathlib import Path
import sys

import numpy as np
import pytest

from mockingbird.retrieval import (RATE, alignment, describe, fit_ranker, ranked_labels,
                                   resample, search, similarities)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"02_retrieval"))
from experiment import measure, fit_sound


def phrase():
    t = np.arange(4000) / RATE
    return np.concatenate([np.sin(2*np.pi*f*t)*np.hanning(len(t)) for f in [700, 930, 740]])


@pytest.mark.parametrize("x", [np.zeros(RATE), np.ones(20), np.full(RATE, np.nan)])
def test_reject_empty_query(x):
    with pytest.raises(ValueError):
        describe(x)


def test_padding_is_not_a_duration_label():
    x = phrase()
    short, a = describe(np.pad(x, (3200, 3200)))
    long, b = describe(np.pad(x, (16000, 48000)))
    assert abs(len(a)-len(b)) < RATE*.04
    assert np.isclose(short[0], long[0], atol=.05)
    assert np.allclose(resample(np.column_stack((x, x)), RATE), x)


def test_alignment_and_ranker():
    x = np.arange(12, dtype="f")/12
    scores = alignment(x, x, np.stack([x, x[::-1]]), np.stack([x, x[::-1]]))
    assert scores[0] == 0 and scores[1] < 0
    block = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
    w = fit_ranker([(block, np.array([0, 1]))], 2)
    assert w[0] > w[1] >= 0
    assert np.array_equal((block@w).argmax(1), [0, 1])


def test_one_vote_per_label():
    labels = np.array(["A", "B", "A", "C"])
    scores = np.array([.6, .3, .8, .1])
    assert list(ranked_labels(scores, labels)) == [2, 1, 3]
    assert measure(scores[None, :], labels, ["B"])["mrr"] == .5


def test_search_and_classification():
    x = phrase()
    d, _ = describe(x)
    assert np.isfinite(similarities(d, d[None, :])).all()
    index = {k: np.array(["example"]) for k in ["label", "author", "license", "audio", "source", "cue"]}
    index.update(gallery=np.array(["songs"]), features=d[None, :])
    assert search(x, RATE, index, "songs")[0]["label"] == "example"
    with pytest.raises(ValueError, match="No references"):
        search(x, RATE, index, "songs", candidates=["other"])
    labels = np.array(["a", "b"])
    model = fit_sound(np.eye(2), labels, labels)
    assert np.isfinite(model["weights"]).all()
