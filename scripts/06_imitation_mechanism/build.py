"""Select a rule using only field recordings and simulated event sequences."""

import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_global_search"))
from collect import location
from mockingbird.field_files import unpack
from mockingbird.imitation import (
    STYLES,
    POINTS,
    FOLDER,
    INDEX,
    ROOT,
    TERMS,
    describe_notes,
    imitate,
    performances,
    phrases,
    similarities,
)
from mockingbird.retrieval import read_audio

# Reserve the ten species with human species labels, plus all regional additions.
RESERVED = {
    "Black-capped Chickadee",
    "Black-throated Blue Warbler",
    "Common Yellowthroat",
    "Mourning Dove",
    "Northern Cardinal",
    "Prairie Warbler",
    "Red-eyed Vireo",
    "Sora",
    "Veery",
    "White-throated Sparrow",
}


def simulate(notes, seed):
    """Draw a new performance with a variable register, lost events and varying timing."""
    rng = np.random.default_rng(seed)
    x = imitate(
        notes,
        rng.uniform(0.06, 0.21),
        rng.uniform(0.25, 0.95),
        rng.uniform(0.85, 1.45),
        rng.uniform(0.16, 0.53),
        rng.random() < 0.3,
    )
    keep = rng.random(len(x)) > 0.12
    keep[x[:, 2].argmax()] = True
    x = x[keep]
    x[:, 0] += rng.normal(0, 0.012, len(x))
    x[:, 1] *= rng.uniform(0.75, 1.25, len(x))
    x[:, 3] += rng.normal(0, 0.06, len(x))
    if rng.random() < 0.25:
        x[:, 5] = 0.0
    return describe_notes(x)


def select(samples, patterns):
    labels = np.array([r["label"] for r, _, _ in samples])
    groups = np.array([r["group"] for r, _, _ in samples])
    templates = patterns[[w for _, w, _ in samples]].reshape(-1, 7, POINTS)
    order = np.argsort(labels, kind="stable")
    names, first = np.unique(labels[order], return_index=True)
    programs = [p for n in range(1, len(TERMS) + 1) for p in combinations(range(len(TERMS)), n)]
    weights = np.array([[k in p for k in range(len(TERMS))] for p in programs], dtype="f")
    weights /= weights.sum(1, keepdims=True)
    total = np.zeros((len(names), len(weights)))
    counts = np.zeros(len(names))
    for i, (entry, _, notes) in enumerate(samples):
        same = groups[order] == entry["group"]
        if not np.any((labels[order] == entry["label"]) & ~same):
            continue
        target = np.searchsorted(names, entry["label"])
        for trial in range(3):
            query = simulate(notes, 20261229 + i * 3 + trial)
            values = similarities(query, templates) @ weights.T
            support = values.reshape(len(labels), len(STYLES), -1)[order]
            scores = 0.08 * np.log(np.exp(support / 0.08).mean(1))
            scores[same] = 0
            denom = np.maximum(1, np.add.reduceat((~same).astype(int), first))
            avg = np.add.reduceat(scores, first, axis=0) / denom[:, None]
            combined = avg + np.maximum.reduceat(scores, first, axis=0)
            ranks = (
                1
                + (combined > combined[target]).sum(0)
                + 0.5 * ((combined == combined[target]).sum(0) - 1)
            )
            total[target] += 1 / ranks
            counts[target] += 1
    obj = (total[counts > 0] / counts[counts > 0, None]).mean(0)
    best = min(np.flatnonzero(obj >= obj.max() - 0.002), key=lambda i: (len(programs[i]), -obj[i], i))
    with (FOLDER / "development.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["terms", "macro_mrr"])
        for i in np.argsort(-obj):
            out.writerow([" ".join(TERMS[k] for k in programs[i]), obj[i]])
    choice = programs[best]
    info = dict(
        terms=[TERMS[k] for k in choice],
        tested=len(programs),
        bird_species=len(names),
        target_species=int((counts > 0).sum()),
        simulations=int(counts.sum()),
        human_examples=0,
    )
    (FOLDER / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)
    return choice


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (ROOT / "resources/configs/program_sources.csv").open(encoding="utf8") as f:
        items = list(csv.DictReader(f))
    with (ROOT / "resources/configs/china_recordings.csv").open(encoding="utf8") as f:
        asia = {r["observation"]: r for r in csv.DictReader(f)}
    # Only original bird sounds enter this loop. Never open the previous fitted indexes.
    windows, starts, owners, audible, samples, development = [], [], [], [], [], []
    for i, r in enumerate(items):
        if r["corpus"] == "inat":
            item = asia[r["group"].removeprefix("inat-")]
            path = FOLDER / "full" / (item["sound"] + ".wav")
            unpack(item, path, location(item))
            r["audio"] = str(path.relative_to(ROOT))
        wave = read_audio(ROOT / r["audio"])
        samples.append(len(wave))
        for start, events in phrases(wave):
            if r["corpus"] == "multi" and r["label"] not in RESERVED and len(events):
                development.append((r, len(windows), events))
            owners.append(i)
            starts.append(start)
            audible.extend([len(events) > 0] * len(STYLES))
            windows.append([describe_notes(e) for e in performances(events)])
        if i % 100 == 0:
            print(i, flush=True)
    patterns = np.asarray(windows)
    selected = select(development, patterns)
    fields = ("audio", "label", "zh", "group", "author", "source", "license")
    staging = INDEX.with_suffix(".building.npz")
    np.savez_compressed(
        staging,
        patterns=patterns.reshape(-1, 7, POINTS),
        starts=starts,
        owner=owners,
        audible=audible,
        samples=samples,
        selected=selected,
        **{k: [r[k] for r in items] for k in fields},
    )
    staging.replace(INDEX)


if __name__ == "__main__":
    main()
