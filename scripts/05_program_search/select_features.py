"""Simulate a new recording for every development query. Never score its own source."""

from itertools import combinations
import json
import numpy as np
from library import OUT, OLD, ROOT, rows, write, read_audio
from prepare_transfer import V2
from mockingbird.sound_rules import SCALES, stack, traits, votes


def sounds():
    return [r for r in rows(OLD / "references.csv") if r["corpus"] in ("vis", "fg", "sk")]


def prepare():
    refs = sounds()
    x = stack([traits(read_audio(ROOT / r["audio"]), False) for r in refs])
    groups = {r["audio"]: r["group"] for r in refs}
    label = np.array([r["label"] for r in refs])
    source = np.array([r["group"] for r in refs])
    assert len(set(source)) == len(refs)
    cases = []
    for r in rows(OLD / "queries.csv"):
        if r["target"] not in groups:
            continue
        other = source != groups[r["target"]]
        if np.any(other & (label == r["label"])):
            q = traits(read_audio(ROOT / r["audio"]), True)
            cases.append((votes(q, x, SCALES), other, r["label"]))
    yield "human", cases, label

    birdvox = {r["label"] for r in rows(OLD / "queries.csv") if r["corpus"] == "birdvox"}
    items = rows(OUT / "sources.csv")
    with np.load(V2 / "traits.npz") as z:
        keep = [i for i, r in enumerate(items) if r["corpus"] == "multi" and r["label"] not in birdvox]
        x = {key: z[key][keep] for key in SCALES}
    label = np.array([items[i]["label"] for i in keep])
    source = np.array([items[i]["group"] for i in keep])
    cases = []
    for i, truth in enumerate(label):
        other = source != source[i]
        if np.any(other & (label == truth)):
            q = {k: x[k][i] for k in SCALES}
            cases.append((votes(q, x, SCALES), other, truth))
    yield "bird", cases, label


def measure(cases, label, programs):
    # Compute the same mean of maximum and average as order(), in batches.
    order = np.argsort(label, kind="stable")
    names, first = np.unique(label[order], return_index=True)
    allowed = np.stack([r[1] for r in cases])[:, order]
    counts = np.add.reduceat(allowed, first, axis=1)
    truth = np.searchsorted(names, [r[2] for r in cases])
    assert np.all(counts[np.arange(len(cases)), truth] > 0)
    weights = 1 / np.bincount(truth)[truth]
    x = np.stack([r[0] for r in cases])[:, order, :]
    scores = []
    for start in range(0, len(programs), 16):
        block = programs[start : start + 16]
        mask = np.array([[k in expr for k in SCALES] for expr in block], dtype="f")
        sim = x @ mask.T
        sim *= allowed[:, :, None]
        mean = np.add.reduceat(sim, first, axis=1) / np.maximum(counts, 1)[:, :, None]
        best = np.maximum.reduceat(np.where(allowed[:, :, None], sim, -np.inf), first, axis=1)
        result = np.where(counts[:, :, None] > 0, best + mean, -np.inf)
        hit = result[np.arange(len(cases)), truth, None, :]
        rank = 1 + (result > hit).sum(1) + 0.5 * ((result == hit).sum(1) - 1)
        scores.extend(np.average(1 / rank, axis=0, weights=weights))
    chance = np.mean(1 / np.arange(1, len(names) + 1))
    return np.array(scores), chance


def main():
    programs = [p for size in range(1, 5) for p in combinations(SCALES, size)]
    results = {}
    target = np.zeros(len(programs))
    details = {}
    for task, cases, labels in prepare():
        print(task, len(cases), flush=True)
        metric, chance = measure(cases, labels, programs)
        results[task] = metric
        target += 0.5 * (metric - chance) / (1 - chance)
        details[task] = dict(
            n=len(cases), classes=len(set(labels)), targets=len(set(r[2] for r in cases))
        )
    winner = min(
        np.flatnonzero(target >= target.max() - 0.002), key=lambda i: (len(programs[i]), -target[i], i)
    )
    summary = dict(
        features=programs[winner], objective=float(target[winner]), tested=len(programs), tasks=details
    )
    write(
        V2 / "search.csv",
        [
            dict(
                features=" ".join(programs[i]),
                objective=target[i],
                human=results["human"][i],
                bird=results["bird"][i],
            )
            for i in np.argsort(-target)
        ],
    )
    (V2 / "selected.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
