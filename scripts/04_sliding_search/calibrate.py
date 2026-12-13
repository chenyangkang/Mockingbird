"""Estimate a background score for each reference without using any test targets."""

import hashlib

import numpy as np

from build import PROJECT, BASE, OUT, csv_rows, read_audio
from train import V1
from simulation import voiced_proxy
from mockingbird.embeddings import BirdEncoder
from mockingbird.retrieval import RATE
from mockingbird.window_search import load_sequence, analyze, prepare_search, temporal


def background(index, seq):
    # One recording from each training species. These species are outside both tests.
    ids = seq["train_ids"]
    _, first = np.unique(index["label"][ids], return_index=True)
    for i in ids[first]:
        audio = read_audio(PROJECT / index["audio"][i])
        yield "proxy", voiced_proxy(audio, int(i) + 42, bool(i % 2))
    # Balance the natural human examples across coarse sound types.
    rows = [
        r
        for r in csv_rows(V1 / "queries.csv")
        if r["target"] and r["corpus"] in ("vis", "fg", "sk", "dev")
    ]
    rng = np.random.default_rng(41)
    for label in sorted(set(r["label"] for r in rows)):
        pool = [r for r in rows if r["label"] == label]
        for i in rng.choice(len(pool), min(12, len(pool)), replace=False):
            yield "public", read_audio(PROJECT / pool[i]["audio"])


def score_background(index, seq, encoder, examples):
    sample = {"proxy": [], "public": []}
    cache = OUT / "background"
    cache.mkdir(exist_ok=True)
    for i, (group, wave) in enumerate(examples):
        key = hashlib.sha256(wave.tobytes()).hexdigest()
        file = cache / (key + ".npz")
        if not file.exists():
            q = prepare_search(wave, analyze(wave, RATE, encoder), index, encoder, "voice")
            melody = q.pop("melody") or {}
            np.savez_compressed(file, **q, **{"m_" + k: v for k, v in melody.items()})
        with np.load(file) as z:
            q = {k: z[k] for k in z.files if not k.startswith("m_")}
            m = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        keep = np.ones(len(index["label"]), bool)
        timing = temporal(dict(q, reliability=0.2 * q["reliability"]), index, seq, keep)[0]
        rhythm = temporal(dict(q, reliability=0 * q["reliability"]), index, seq, keep)[0]
        tune = temporal(m, index, seq, keep)[0] if m else np.full(len(keep), np.nan)
        sample[group].append([timing, rhythm, tune])
        if i % 25 == 0:
            print(i, group, flush=True)
    return sample


def calibrate():
    index = dict(np.load(BASE / "transfer.npz"))
    seq = load_sequence(OUT, BASE / "transfer.npz", calibrated=False)
    encoder = BirdEncoder()
    sample = score_background(index, seq, encoder, background(index, seq))
    np.savez_compressed(
        OUT / "background.npz",
        **sample,
        fingerprint=hashlib.sha256((OUT / "voice.npz").read_bytes()).hexdigest(),
    )
    print({k: len(v) for k, v in sample.items()})


if __name__ == "__main__":
    calibrate()
