"""Freeze the selected expression and test it against the previous app on identical inputs."""

import json
from pathlib import Path
import sys

import numpy as np

from library import CHINA, OLD, OUT, ROOT, SOURCES, load, read_audio, rows, write
from mockingbird.phrase_program import Bank, features, identify
from mockingbird.retrieval import RATE
from mockingbird.transfer import COMMON

sys.path.append(str(Path(__file__).resolve().parents[1] / "04_sliding_search"))
from simulation import voiced_proxy


def trials():
    groups = {r["audio"]: r["group"] for r in rows(OLD / "references.csv")}
    for r in rows(OLD / "queries.csv"):
        if r["corpus"] == "birdvox":
            yield (
                "human",
                Path(r["audio"]).name,
                r["label"],
                groups[r["target"]],
                read_audio(ROOT / r["audio"]),
            )
    playback = {r["sound"]: r for r in rows(SOURCES / "playback.csv")}
    for r in rows(CHINA / "held_out_birds.csv"):
        name = r["sound"]
        info = playback[name]
        wave = read_audio(ROOT / info["full"])
        left = max(0, min(int(r["start"]) - int(1.5 * RATE), len(wave) - 6 * RATE))
        for style in ("hum", "syllable"):
            x = voiced_proxy(wave[left : left + 6 * RATE], int(name), style == "syllable")
            yield style, name, r["label"], None, x


def prompt_test(rule):
    prompts = [r for r in rows(OLD / "queries.csv") if r["corpus"] == "eval"]
    paths = sorted({r["target"] for r in prompts})
    bank = Bank.from_tracks(
        [features(read_audio(ROOT / p), imitation=False) for p in paths], paths, paths
    )
    old = {r["query"]: r for r in rows(SOURCES / "prompt_check.csv")}
    for r in prompts:
        name = Path(r["audio"]).name
        assert old[name]["prompt"] == Path(r["target"]).name
        ranked = [paths[i] for i, *_ in identify(read_audio(ROOT / r["audio"]), bank, rule)]
        yield dict(
            kind="prompt",
            scope="five",
            query=name,
            truth=Path(r["target"]).name,
            sliding=int(old[name]["sliding"]),
            program=ranked.index(r["target"]) + 1,
            matches=" | ".join(Path(p).name for p in ranked),
        )


def report(results):
    summary = []
    for kind, scope in sorted({(r["kind"], r["scope"]) for r in results}):
        cases = [r for r in results if r["kind"] == kind and r["scope"] == scope]
        labels = np.array([r["truth"] for r in cases])
        for method in ("sliding", "program"):
            ranks = np.array([r[method] for r in cases])
            summary.append(
                dict(
                    kind=kind,
                    scope=scope,
                    method=method,
                    n=len(cases),
                    targets=len(set(labels)),
                    top1=int(sum(ranks == 1)),
                    top3=int(sum(ranks <= 3)),
                    top5=int(sum(ranks <= 5)),
                    macro_top1=float(
                        np.mean([np.mean(ranks[labels == s] == 1) for s in np.unique(labels)])
                    ),
                    mrr=float(np.mean(1 / ranks)),
                )
            )
    return summary


def main():
    rule = json.loads((OUT / "selected.json").read_text())["rule"]
    print("Testing frozen expression", rule, flush=True)
    bank = load()
    sources = rows(OUT / "sources.csv")
    scopes = {
        "expanded": set(bank.labels),
        "regional": {r["label"] for r in sources if r["zh"]},
        "practice_10": {r["label"] for r in sources if r["zh"] in COMMON},
    }
    previous = {
        (r["kind"], r["query"], r["scope"]): r
        for r in rows(SOURCES / "predictions.csv")
        if r["method"] == "sliding"
    }
    results = list(prompt_test(rule))
    for j, (kind, name, truth, exclude, wave) in enumerate(trials()):
        hits = list(identify(wave, bank, rule, exclude))
        assert all(bank.groups[i] != exclude for i, *_ in hits)
        for scope, choices in scopes.items():
            if truth not in choices:
                continue
            ordered = [bank.labels[i] for i, *_ in hits if bank.labels[i] in choices]
            old = previous[kind, name, scope]
            assert old["truth"] == truth
            results.append(
                dict(
                    kind=kind,
                    scope=scope,
                    query=name,
                    truth=truth,
                    sliding=int(old["rank"]),
                    program=ordered.index(truth) + 1,
                    matches=" | ".join(ordered[:5]),
                )
            )
        if j % 100 == 0:
            print(j, kind, flush=True)
    summary = report(results)
    write(OUT / "predictions.csv", results)
    write(OUT / "metrics.csv", summary)
    print((OUT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
