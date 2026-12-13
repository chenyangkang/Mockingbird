"""Learn which timing and melodic features are shared across recordings of a species."""

import hashlib

import numpy as np
from scipy import optimize, special

from build import BASE, PROJECT, OUT, WINDOW, read_audio
from train import V1
from mockingbird.voice import bird_track, signature, relations


def fit(block, labels, groups):
    """Predict other recordings of the same species with a soft target distribution."""
    allowed = groups[:, None] != groups[None, :]
    positive = (labels[:, None] == labels[None, :]) & allowed
    valid = positive.any(1)
    target = positive[valid] / positive[valid].sum(1, keepdims=True)
    x = block[valid].astype(float)
    scale = np.maximum(np.sqrt(x.var(1).mean(0)), 1e-5)
    x /= scale
    mask = allowed[valid]

    def objective(w):
        scores = np.where(mask, x @ w, -1.0e6)
        loss = special.logsumexp(scores, axis=1) - (target * scores).sum(1)
        grad = np.einsum("ij,ijk->k", special.softmax(scores, axis=1) - target, x)
        return loss.mean() + 0.02 * (w @ w), grad / len(x) + 0.04 * w

    n = x.shape[-1]
    res = optimize.minimize(objective, np.zeros(n), jac=True, bounds=[(0, None)] * n, method="L-BFGS-B")
    if not res.success:
        raise ValueError(res.message)
    return res.x / scale, int(valid.sum())


def train():
    index = dict(np.load(BASE / "transfer.npz"))
    seq = dict(np.load(OUT / "sequences.npz"))
    rows = []
    for i in np.unique(seq["owner"]):
        wave = read_audio(PROJECT / seq["source"][i])
        for start in seq["starts"][seq["owner"] == i]:
            rows.append(signature(*bird_track(wave[start : start + WINDOW])))
    features = np.stack(rows)
    demo = np.load(V1 / "public_examples.npz")
    keep = (index["corpus"] == "multi") & ~np.isin(index["label"], demo["bird_label"])
    ids, first = np.unique(seq["owner"], return_index=True)
    train_ids = ids[keep[ids]]
    ref = features[first[keep[ids]]]
    labels, groups = index["label"][train_ids], index["group"][train_ids]
    block = relations(ref, ref)
    params, n = fit(block, labels, groups)
    beats, _ = fit(block[:, :, :7], labels, groups)
    print(n, len(set(labels)), "full and beat-only coefficients", params, beats)
    fingerprint = hashlib.sha256((OUT / "sequences.npz").read_bytes()).hexdigest()
    np.savez_compressed(
        OUT / "voice.npz",
        features=features,
        weights=params,
        beats=beats,
        train_ids=train_ids,
        fingerprint=fingerprint,
    )


if __name__ == "__main__":
    train()
