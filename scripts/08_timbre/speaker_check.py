"""Swap timbre between a person's attempts while keeping their timing scores fixed."""

import csv
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

from evaluate_timbre import pool, category_bank
from build_timbre import FOLDER
from library import OLD, ROOT, read_audio, rows, write
from mockingbird import timbre
from mockingbird.rule_matcher import KEYS
from mockingbird.sound_rules import traits, votes


def shuffle_counts(correct):
    """Exact distribution over the assignments of this speaker's timbre vectors."""
    correct = np.asarray(correct)
    n = len(correct)
    counts = [sum(int(correct[i, j]) for i, j in enumerate(p)) for p in permutations(range(n))]
    return np.bincount(counts, minlength=n + 1) / len(counts)


def groups(queries, labels):
    # Only the first release has unrounded IDs. Never pool recording and label prompts.
    path = next((ROOT / "data/00_setup/sk").glob("*/vocal_imitations.csv"))
    with path.open(encoding="utf-8-sig", errors="replace") as f:
        exact = {r["filename"]: r["participant_id"] for r in csv.DictReader(f)}
    by_person = defaultdict(list)
    for r in queries:
        p = Path(r["audio"])
        if r["corpus"] == "sk" and p.parents[1].name == "vocal_imitations" and r["label"] in labels:
            mode = "after_audio" if r["target"] else "from_name"
            by_person[mode, exact[p.name]].append(r)
    return by_person


def check(bank, persons, mode):
    labels = bank["label"]
    keep = np.ones(len(labels), bool)
    null = np.array([1.0])
    total = baseline = observed = groups_used = 0
    for (task, _), items in persons.items():
        if task != mode or len(set(r["label"] for r in items)) < 2:
            continue
        groups_used += 1
        waves = [read_audio(ROOT / r["audio"]) for r in items]
        extra = np.stack([timbre.compare(timbre.profile(x), bank).sum(1) for x in waves])
        correct = []
        for r, x in zip(items, waves):
            old = (votes(traits(x, True), bank, KEYS) - bank["bias"]).sum(1)
            names, score = pool(labels, np.column_stack([old, old[:, None] + extra.T]), keep)
            wins = names[np.argmax(score, axis=0)] == r["label"]
            baseline += int(wins[0])
            correct.append(wins[1:])
        total += len(items)
        observed += int(np.trace(correct))
        null = np.convolve(null, shuffle_counts(correct))
    return dict(
        task=mode,
        people=groups_used,
        clips=total,
        four=baseline,
        matched=observed,
        shuffled_average=np.arange(len(null)) @ null,
        tail=null[observed:].sum(),
    )


if __name__ == "__main__":
    bank = category_bank()
    persons = groups(rows(OLD / "queries.csv"), bank["label"])
    out = [check(bank, persons, t) for t in ("after_audio", "from_name")]
    write(FOLDER / "speaker_check.csv", out)
    print(out)
