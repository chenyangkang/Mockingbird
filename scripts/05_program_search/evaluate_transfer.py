"""Measure a frozen feature set on known evaluation files and on text-prompted imitations."""

import json
from pathlib import Path

import numpy as np

from library import OLD, OUT, ROOT, rows, write, read_audio
from evaluate import trials, report
from prepare_transfer import V2
from select_features import sounds
from mockingbird.transfer import COMMON
from mockingbird.sound_rules import stack, traits, votes, order


def offsets(controls, library, keys):
    if controls is None:
        return 0.0
    return np.mean([votes(row, library, keys) for row in controls], axis=0)


def test_audio(keys, controls):
    items = rows(OUT / "sources.csv")
    labels = np.array([r["label"] for r in items])
    groups = np.array([r["group"] for r in items])
    scopes = {
        "expanded": set(labels),
        "regional": {r["label"] for r in items if r["zh"]},
        "practice_10": {r["label"] for r in items if r["zh"] in COMMON},
    }
    old = {(r["kind"], r["query"], r["scope"]): r for r in rows(OUT / "predictions.csv")}
    with np.load(V2 / "traits.npz") as z:
        library = dict(z)
    bias = offsets(controls, library, keys)
    for kind, name, truth, exclude, wave in trials():
        q = traits(wave, True)
        values = (votes(q, library, keys) - bias).mean(1)
        allowed = groups != exclude if exclude is not None else np.ones(len(items), bool)
        ids = order(values, labels, allowed)
        assert all(allowed[ids])
        for scope, keep in scopes.items():
            if truth not in keep:
                continue
            ranked = [labels[i] for i in ids if labels[i] in keep]
            prev = old[kind, name, scope]
            assert truth == prev["truth"]
            yield dict(
                kind=kind,
                scope=scope,
                query=name,
                truth=truth,
                sliding=int(prev["sliding"]),
                program=ranked.index(truth) + 1,
                matches=" | ".join(ranked[:5]),
            )


def human_check(keys, controls):
    examples = rows(OLD / "queries.csv")
    files = sorted({r["target"] for r in examples if r["corpus"] == "eval"})
    bank = stack([traits(read_audio(ROOT / p), False) for p in files])
    bias = offsets(controls, bank, keys)
    old = {r["query"]: r for r in rows(OUT / "predictions.csv") if r["kind"] == "prompt"}
    for r in examples:
        if r["corpus"] != "eval":
            continue
        q = traits(read_audio(ROOT / r["audio"]), True)
        ranked = [files[i] for i in np.argsort(-(votes(q, bank, keys) - bias).mean(1))]
        name = Path(r["audio"]).name
        yield dict(
            kind="prompt",
            scope="five",
            query=name,
            truth=Path(r["target"]).name,
            sliding=int(old[name]["sliding"]),
            program=ranked.index(r["target"]) + 1,
            matches=" | ".join(Path(p).name for p in ranked),
        )


def test_memory(keys, controls):
    items = sounds()
    labels = np.array([r["label"] for r in items])
    library = stack([traits(read_audio(ROOT / r["audio"]), False) for r in items])
    bias = offsets(controls, library, keys)
    queries = rows(OLD / "queries.csv")
    training = {r["participant"] for r in queries if r["target"] and r["corpus"] == "sk"}
    for r in queries:
        if r["target"] or r["corpus"] != "sk":
            continue
        q = traits(read_audio(ROOT / r["audio"]), True)
        scores = (votes(q, library, keys) - bias).mean(1)
        ids = order(scores, labels, np.ones(len(labels), bool))
        ranked = labels[ids].tolist()
        yield dict(
            query=Path(r["audio"]).name,
            truth=r["label"],
            known_id=r["participant"] in training,
            rank=ranked.index(r["label"]) + 1,
            matches=" | ".join(ranked[:5]),
        )


def evaluate(folder, controls):
    chosen = json.loads((folder / "selected.json").read_text())
    keys = chosen["features"]
    results = list(test_audio(keys, controls)) + list(human_check(keys, controls))
    write(folder / "predictions.csv", results)
    write(folder / "metrics.csv", report(results))
    memory = list(test_memory(keys, controls))
    write(folder / "text_prompts.csv", memory)
    print((folder / "metrics.csv").read_text())
    print(len(memory), [sum(r["rank"] <= k for r in memory) for k in (1, 3, 5)])


if __name__ == "__main__":
    from calibrate_rules import V3

    evaluate(V2, None)
    with np.load(V3 / "controls.npz") as z:
        controls = dict(z)
    evaluate(V3, [{k: v[i] for k, v in controls.items()} for i in range(len(controls["pace"]))])
