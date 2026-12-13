"""Reference isolation and species matching invariants."""
import csv
from pathlib import Path

import numpy as np
import pytest

from mockingbird.transfer import COMMON, imitation_scores

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT/"data/03_global_search/china_v1/model"


@pytest.mark.skipif(not (OUT/"transfer.npz").exists(), reason="Install the regional library")
def test_gallery_and_exclusions():
    with (OUT/"china_gallery.csv").open() as f:
        gallery = list(csv.DictReader(f))
    with (OUT/"held_out_birds.csv").open() as f:
        test = list(csv.DictReader(f))
    for field in ("sound","observation","pcm","sha256"):
        assert not {r[field] for r in gallery} & {r[field] for r in test}
    assert not {(r["label"],r["author"]) for r in gallery} & {(r["label"],r["author"]) for r in test}
    assert len({(r["label"],r["author"]) for r in gallery}) == len(gallery)
    assert set(COMMON) <= {r["zh"] for r in test}
    with np.load(OUT/"transfer.npz") as z:
        assert set(z["zh"]) == {r["zh"] for r in gallery} | {""}
        assert len(z["whistles"]) == len(z["features"]) == len(z["offset"])
        assert len(np.unique(z["label"])) == 197
        assert all((PROJECT/file).is_file() for file in z["audio"])
        assert np.isfinite(z["whistles"]).all()


@pytest.mark.skipif(not (OUT/"transfer.npz").exists(), reason="Install the regional library")
def test_excluded_reference_has_no_vote():
    index = dict(np.load(OUT/"transfer.npz"))
    keep = np.arange(len(index["features"])) != 0
    q, e = index["features"][1], index["embeddings"][1]
    before = imitation_scores(q,e,index,keep)
    index["offset"][0] = -1e10
    index["whistles"][0] *= 1e6
    assert np.allclose(imitation_scores(q,e,index,keep),before)
