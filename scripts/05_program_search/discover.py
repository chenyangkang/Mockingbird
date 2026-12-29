"""Exhaustively search a small grammar using development examples only."""

from itertools import combinations
import json
import numpy as np

from library import OLD, OUT, ROOT, load, read_audio, rows, write
from mockingbird.phrase_program import Bank, TERMS, features, score

OPERATORS = ("mean", "both", "min")


def candidates():
    # No repeated term, no two syntaxes for the same three-way minimum.
    yield from TERMS
    for a, b in combinations(TERMS, 2):
        for op in OPERATORS:
            pair = (op, a, b)
            yield pair
            for c in TERMS:
                if c in (a, b):
                    continue
                for outer in OPERATORS:
                    if outer == op == "min" and TERMS.index(c) < TERMS.index(b):
                        continue
                    yield (outer, pair, c)


def reciprocal(values, truth):
    hit = values[:, truth, None]
    greater = (values > hit).sum(1)
    ties = (values == hit).sum(1) - 1
    return 1 / (1 + greater + 0.5 * ties)


def human_tasks(records):
    for corpus in ("vis", "fg", "sk", "dev"):
        examples = [r for r in records if r["corpus"] == corpus and r["target"]]
        targets = sorted({r["target"] for r in examples})
        bank = Bank.from_tracks(
            [features(read_audio(ROOT / p), imitation=False) for p in targets], targets, targets
        )
        for r in examples:
            q, _ = features(read_audio(ROOT / r["audio"]), imitation=True)
            yield corpus, q, bank, targets.index(r["target"])


def bird_task(records, programs):
    excluded = {r["label"] for r in records if r["corpus"] == "birdvox"}
    bank = load()
    sources = rows(OUT / "sources.csv")
    ids = [i for i, r in enumerate(sources) if r["corpus"] == "multi" and r["label"] not in excluded]
    windows = np.isin(bank.owner, ids)
    assert windows.sum() == len(ids)
    data = bank.rows[windows]
    labels, groups = bank.labels[ids], bank.groups[ids]
    order = labels.argsort(kind="stable")
    unique, first, classes = np.unique(labels[order], return_index=True, return_inverse=True)
    gallery = Bank(
        data[order], bank.offsets[windows][order], np.arange(len(ids)), labels[order], groups[order]
    )
    sums = np.zeros((len(unique), len(programs)))
    counts = np.zeros(len(unique))
    for i, target in enumerate(classes):
        other = gallery.groups != gallery.groups[i]
        if not np.any(other & (classes == target)):
            continue
        values = score(gallery.rows[i : i + 1], gallery, programs)[0]
        values[:, ~other] = -np.inf
        per_species = np.maximum.reduceat(values, first, axis=1)
        sums[target] += reciprocal(per_species, target)
        counts[target] += 1
    return (sums[counts > 0] / counts[counts > 0, None]).mean(0), int(counts.sum()), len(unique)


def discover():
    records = rows(OLD / "queries.csv")
    rules = list(candidates())
    print("Checking", len(rules), "programs", flush=True)
    totals = {}
    for i, (name, q, bank, target) in enumerate(human_tasks(records)):
        values = score(q, bank, rules)[0]
        totals.setdefault(name, []).append(reciprocal(values, target))
        if i % 100 == 0:
            print(name, i, flush=True)
    human = np.mean([np.mean(v, axis=0) for v in totals.values()], axis=0)
    bird, n, species = bird_task(records, rules)
    # Equal weight for cross-vocalization and across-recording transfer.
    objective = 0.5 * (human + bird)
    size = np.array([1 if isinstance(r, str) else 2 if isinstance(r[1], str) else 3 for r in rules])
    # Prefer the shortest expression within 0.002 mean reciprocal rank of the best.
    close = np.flatnonzero(objective >= objective.max() - 0.002)
    winner = min(close, key=lambda i: (size[i], -objective[i], i))
    report = dict(
        rule=rules[winner],
        program_count=len(rules),
        human_trials={k: len(v) for k, v in totals.items()},
        bird_trials=n,
        bird_species=species,
        mean_reciprocal_rank=float(objective[winner]),
        human=float(human[winner]),
        bird=float(bird[winner]),
    )
    (OUT / "selected.json").write_text(json.dumps(report, indent=2) + "\n")
    write(
        OUT / "development.csv",
        [
            dict(
                program=json.dumps(rules[i]),
                human=human[i],
                bird=bird[i],
                objective=objective[i],
                terms=size[i],
            )
            for i in np.argsort(-objective)
        ],
    )
    print(report, flush=True)


if __name__ == "__main__":
    discover()
