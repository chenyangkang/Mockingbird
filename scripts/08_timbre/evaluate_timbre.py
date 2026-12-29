"""Measure timbre transfer with fixed rules and unchanged four-feature scores."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_program_search"))
from build_timbre import FOLDER, CALIBRATION
from library import ROOT, OLD, CHINA, SOURCES, rows, write
from mockingbird import timbre
from mockingbird.retrieval import RATE, read_audio
from mockingbird.rule_matcher import INDEX, KEYS, load_index
from mockingbird.sound_rules import traits, votes, stack
from mockingbird.transfer import COMMON

METHODS = ("four", "with_timbre", *timbre.GROUPS, "timbre_only")


def pool(labels, values, keep):
    ids = np.flatnonzero(keep)
    ids = ids[np.argsort(labels[ids], kind="stable")]
    names, first, count = np.unique(labels[ids], return_index=True, return_counts=True)
    scores = values[ids]
    return names, 0.5 * (
        np.maximum.reduceat(scores, first, axis=0)
        + np.add.reduceat(scores, first, axis=0) / count[:, None]
    )


def scores(wave, bank, human=True):
    base = votes(traits(wave, human), bank, KEYS) - bank["bias"]
    raw = timbre.profile(wave)
    colour = (
        timbre.compare(raw, bank)
        if human
        else bank["expected"] - abs(timbre.percentile(raw, bank["birds"]) - bank["timbre"]).mean(-1)
    )
    total = base.sum(1)
    return np.column_stack(
        (
            total / 4,
            (total + colour.sum(1)) / 7,
            (total[:, None] + colour) / 5,
            colour.mean(1),
            base[:, :3].mean(1),
        )
    )


def trial(task, key, truth, bank, values, keep, person=""):
    names, matrix = pool(bank["label"], values, keep)
    k = names.tolist().index(truth)
    row = dict(task=task, key=key, target=truth, person=person, classes=len(names))
    for i, method in enumerate(METHODS):
        ranking = np.argsort(-matrix[:, i], kind="stable")
        row[method] = ranking.tolist().index(k) + 1
        if i < 2:
            row[method + "_first"] = names[ranking[0]]
    # Diagnostic pairs only. Find the alternative closest to the true class
    # in the old three rhythm scores, without seeing any of the timbre scores.
    delta = abs(matrix[:, -1] - matrix[k, -1])
    delta[k] = np.inf
    other = delta.argmin()
    row.update(other=names[other], rhythm_gap=delta[other])
    for i, method in enumerate(METHODS):
        d = matrix[k, i] - matrix[other, i]
        row[method + "_win"] = float(d > 0) + 0.5 * (d == 0)
    return row


def categories(queries):
    bank = category_bank()
    keep = np.ones(len(bank["label"]), bool)
    for i, row in enumerate(queries):
        if row["corpus"] != "sk" or row["label"] not in bank["label"]:
            continue
        wave = read_audio(ROOT / row["audio"])
        task = "after_audio" if row["target"] else "from_name"
        yield trial(task, i, row["label"], bank, scores(wave, bank), keep, row["participant"])


def category_bank():
    refs = [r for r in rows(OLD / "references.csv") if r["corpus"] in CALIBRATION]
    return sound_bank(refs)


def sound_bank(refs):
    sounds = [read_audio(ROOT / r["audio"]) for r in refs]
    profiles = np.stack([timbre.profile(x) for x in sounds])
    with np.load(timbre.INDEX, allow_pickle=False) as data:
        extra = timbre.calibrate(profiles, data["birds"], data["people"])
    with np.load(INDEX.parent / "controls.npz", allow_pickle=False) as controls:
        keys = (*KEYS, "clarity")
        baseline = [dict(zip(keys, row)) for row in zip(*(controls[k] for k in keys))]
    bank = stack([traits(x, False) for x in sounds])
    bias = np.mean([votes(q, bank, KEYS) for q in baseline], axis=0)
    return dict(**bank, bias=bias, label=np.array([r["label"] for r in refs]), **extra)


def prompts(queries):
    paths = sorted({r["target"] for r in queries if r["corpus"] == "eval"})
    bank = sound_bank([dict(audio=p, label=Path(p).name) for p in paths])
    keep = np.ones(len(paths), bool)
    old = {
        r["query"]: int(r["program"])
        for r in rows(INDEX.parent / "predictions.csv")
        if r["kind"] == "prompt"
    }
    for i, r in enumerate(queries):
        if r["corpus"] != "eval":
            continue
        wave = read_audio(ROOT / r["audio"])
        result = trial("prompt", i, Path(r["target"]).name, bank, scores(wave, bank), keep)
        assert result["four"] == old[Path(r["audio"]).name]
        yield result


def species(queries):
    bank = timbre.extend(load_index())
    groups = {r["audio"]: r["group"] for r in rows(OLD / "references.csv")}
    old = {r["query"]: r for r in rows(INDEX.parent / "predictions.csv") if r["kind"] == "human"}
    for i, row in enumerate(queries):
        if row["corpus"] != "birdvox":
            continue
        wave = read_audio(ROOT / row["audio"])
        mask = bank["group"] != groups[row["target"]]
        result = trial("birdvox", i, row["label"], bank, scores(wave, bank), mask, row["participant"])
        assert result["four"] == int(old[Path(row["audio"]).name]["program"])
        yield result
    info = {r["sound"]: r for r in rows(SOURCES / "playback.csv")}
    masks = {"practice": np.isin(bank["zh"], COMMON), "region": bank["zh"] != ""}
    for r in rows(CHINA / "held_out_birds.csv"):
        assert "inat-" + r["observation"] not in bank["group"]
        wave = read_audio(ROOT / info[r["sound"]]["full"])
        left = max(0, min(int(r["start"]) - int(1.5 * RATE), len(wave) - 6 * RATE))
        s = scores(wave[left : left + 6 * RATE], bank, human=False)
        for scope, mask in masks.items():
            if r["label"] in bank["label"][mask]:
                yield trial(scope, r["sound"], r["label"], bank, s, mask, "")


def summary(data):
    for task in sorted(set(x["task"] for x in data)):
        group = [x for x in data if x["task"] == task]
        for method in METHODS:
            ranks = np.array([r[method] for r in group])
            near = [r for r in group if r["rhythm_gap"] <= 0.03]
            yield dict(
                task=task,
                method=method,
                n=len(group),
                classes=group[0]["classes"],
                top1=int((ranks == 1).sum()),
                top3=int((ranks <= 3).sum()),
                mrr=np.mean(1 / ranks),
                close_pairs=len(near),
                wins=sum(r[method + "_win"] for r in near),
            )


def bootstrap(data):
    """Resample participant IDs jointly for the two methods within each prompt type."""
    for task in ("after_audio", "from_name"):
        items = [r for r in data if r["task"] == task]
        ids = np.array([r["person"] for r in items])
        who = np.unique(ids)
        d = np.array([int(r["with_timbre"] == 1) - int(r["four"] == 1) for r in items])
        total = np.array([d[ids == p].sum() for p in who])
        size = np.array([(ids == p).sum() for p in who])
        idx = np.random.default_rng(42).integers(len(who), size=(10000, len(who)))
        diff = total[idx].sum(1) / size[idx].sum(1)
        lo, hi = np.quantile(diff, [0.025, 0.975])
        yield dict(
            task=task,
            groups=len(who),
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            change=d.mean(),
            lo=lo,
            hi=hi,
        )


if __name__ == "__main__":
    queries = rows(OLD / "queries.csv")
    data = list(categories(queries))
    print("Completed categories", len(data), flush=True)
    data.extend(prompts(queries))
    data.extend(species(queries))
    write(FOLDER / "summary.csv", list(summary(data)))
    write(FOLDER / "paired.csv", list(bootstrap(data)))
    for row in data:
        row.pop("person")
    write(FOLDER / "ranks.csv", data)
    print("Completed", Counter(r["task"] for r in data))
