"""Derive physical descriptors for each source, without fitted weights."""

import numpy as np
from library import OUT, ROOT, read_audio, rows
from mockingbird.sound_rules import traits, stack

V2 = OUT.parent / "v2"

if __name__ == "__main__":
    V2.mkdir(exist_ok=True, parents=True)
    result = []
    for i, r in enumerate(rows(OUT / "sources.csv")):
        result.append(traits(read_audio(ROOT / r["audio"]), False))
        if i % 100 == 0:
            print(i, flush=True)
    np.savez_compressed(V2 / "traits.npz", **stack(result))
