"""Cache features by recording content, independent of labels."""
import hashlib

import numpy as np

from catalog import DATA, OUT
from mockingbird.retrieval import describe, read_audio
from mockingbird.embeddings import BirdEncoder


def features(path, encoder):
    waveform = read_audio(path)
    digest = hashlib.sha256(waveform.astype("<f4", copy=False).tobytes()).hexdigest()
    dest = OUT/"features"/(digest + ".npz")
    if not dest.exists():
        x, active = describe(waveform)
        emb, logits = encoder.encode(active)
        dest.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest, acoustic=x, embedding=emb, logits=logits)
    with np.load(dest, allow_pickle=False) as z:
        return z['acoustic'], z['embedding'], z['logits'], digest


def get_all(paths, encoder):
    return tuple(np.stack(a) for a in zip(*(features(p, encoder) for p in paths)))


if __name__ == "__main__":
    encoder = BirdEncoder()
    for i, path in enumerate(sorted(DATA.rglob("*.wav"))):
        if "multi" in path.parts or "Birds33-" in path.name:
            continue
        features(path, encoder)
        if i % 50 == 0:
            print(i, path.name, flush=True)
