"""Build a timbre index alongside the four-feature matcher with no neural dependencies."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_retrieval"))
from catalog import paired
from mockingbird import timbre
from mockingbird.retrieval import read_audio
from mockingbird.rule_matcher import ROOT, load_index

FOLDER = timbre.INDEX.parent
CALIBRATION = ("vis", "fg")


def main():
    FOLDER.mkdir(exist_ok=True, parents=True)
    gallery = load_index()
    collections = [paired(name) for name in CALIBRATION]
    birds = np.stack(
        [timbre.profile(read_audio(ROOT / r["audio"])) for c in collections for r in c["refs"]]
    )
    people = np.stack([timbre.profile(read_audio(p)) for c in collections for p in c["queries"]])
    print("Calibration", len(people), "human clips,", len(birds), "bird clips", flush=True)
    raw = []
    for i, path in enumerate(gallery["audio"]):
        raw.append(timbre.profile(read_audio(ROOT / path)))
        if i % 100 == 0:
            print(i, flush=True)
    tmp = timbre.INDEX.with_suffix(".building.npz")
    np.savez_compressed(tmp, audio=gallery["audio"], birds=birds, **timbre.calibrate(raw, birds, people))
    tmp.replace(timbre.INDEX)
    print("Prepared", len(raw), "field recordings.")


if __name__ == "__main__":
    main()
