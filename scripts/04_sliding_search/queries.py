"""Prepare benchmark features from public queries only. Exclude practice sources from search."""

import hashlib
from pathlib import Path

import numpy as np

from build import BASE, PROJECT, OUT, csv_rows, whistle
from train import V1
from mockingbird.embeddings import BirdEncoder
from mockingbird.retrieval import RATE, read_audio
from mockingbird.window_search import analyze, WINDOW, HOP


def examples():
    demo = np.load(V1 / "public_examples.npz")
    for path, label, group in zip(demo["bird_audio"], demo["bird_label"], demo["bird_group"]):
        yield "human", Path(path).name, label, group, path
    paths = {r["sound"]: r["full"] for r in csv_rows(OUT / "playback.csv")}
    for r in csv_rows(BASE / "held_out_birds.csv"):
        for kind in ("field", "whistle"):
            yield kind, r["sound"], r["label"], None, paths[r["sound"]]


def load_query(kind, path, encoder):
    # The filename never includes the species or reference rank.
    key = f"{kind}-{WINDOW}-{HOP}".encode() + (PROJECT / path).read_bytes()
    cache = OUT / "public_features" / (hashlib.sha256(key).hexdigest() + ".npz")
    if not cache.exists():
        x = read_audio(PROJECT / path)
        if kind == "whistle":
            x = whistle(x)
        q = analyze(x, RATE, encoder)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, seconds=len(x) / RATE, **q)
    with np.load(cache) as z:
        return dict(z)


def synthetic_input(row, style):
    from simulation import voiced_proxy

    x = read_audio(PROJECT / row["full"])
    left = max(0, min(round(float(row["excerpt_start"]) * RATE) - HOP, len(x) - 2 * WINDOW))
    return voiced_proxy(x[left : left + 2 * WINDOW], int(row["sound"]), style == "syllable")


def voice_example(row, style, encoder):
    """Simulate one short remembered phrase, using up to six seconds around the cue."""
    from mockingbird.voice import pitched_phrase

    source = PROJECT / row["full"]
    key = f"voice2-{style}-{WINDOW}-{HOP}-{row['excerpt_start']}-{row['sound']}".encode()
    cache = OUT / "voice_features" / (hashlib.sha256(key + source.read_bytes()).hexdigest() + ".npz")
    if not cache.exists():
        y = synthetic_input(row, style)
        melody, share = pitched_phrase(y)
        q = analyze(y, RATE, encoder)
        m = {} if melody is None else analyze(melody, RATE, encoder)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, share=share, **q, **{"m_" + k: v for k, v in m.items()})
    with np.load(cache) as z:
        return (
            {k: z[k] for k in z.files if not k.startswith("m_")},
            {k[2:]: z[k] for k in z.files if k.startswith("m_")},
        )


if __name__ == "__main__":
    encoder = BirdEncoder()
    for i, (kind, name, _, _, path) in enumerate(examples()):
        load_query(kind, path, encoder)
        if i % 25 == 0:
            print(i, kind, name, flush=True)
    print("Completed", i + 1)
