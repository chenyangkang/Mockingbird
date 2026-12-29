"""Prepare a separate acoustic library from audio and a plain CSV manifest."""

import csv
from pathlib import Path

import numpy as np

from mockingbird.phrase_program import Bank, features
from mockingbird.retrieval import read_audio

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "data/02_retrieval/v1"
CHINA = ROOT / "data/03_global_search/china_v1/model"
SOURCES = ROOT / "data/04_sliding_search/v1"
OUT = ROOT / "data/05_program_search/v1"


def rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(path, items):
    with path.open("w", encoding="utf8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(items[0]))
        table.writeheader()
        table.writerows(items)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = rows(SOURCES / "sources.csv")
    names = {r["label"]: r["zh"] for r in rows(CHINA / "china_gallery.csv")}
    tracks = []
    for i, r in enumerate(sources):
        tracks.append(features(read_audio(ROOT / r["audio"]), imitation=False))
        r["zh"] = names.get(r["label"], "")
        if i % 100 == 0:
            print(i, flush=True)
    bank = Bank.from_tracks(tracks, [r["label"] for r in sources], [r["group"] for r in sources])
    write(OUT / "sources.csv", sources)
    np.savez_compressed(OUT / "patterns.npz", **vars(bank))
    print("Species, sources, windows", len(set(bank.labels)), len(sources), len(bank.rows))


def load():
    with np.load(OUT / "patterns.npz") as data:
        return Bank(**data)


if __name__ == "__main__":
    build()
