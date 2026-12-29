"""No human examples enter build.py. Open held-out queries only after the rule is fixed."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_program_search"))
from evaluate import trials, report
from library import OLD, ROOT, read_audio, rows, write
from calibrate_rules import V3
from mockingbird.imitation import STYLES, FOLDER, load, rank, performances, describe_notes, phrases
from mockingbird.transfer import COMMON


def prompt_bank(paths, selected):
    waves = [read_audio(ROOT / p) for p in paths]
    windows = [(i, start, notes) for i, x in enumerate(waves) for start, notes in phrases(x)]
    data = {k: np.array(paths) for k in ("group", "label", "audio", "author", "license", "source", "zh")}
    data.update(
        selected=selected,
        patterns=np.stack([describe_notes(v) for _, _, n in windows for v in performances(n)]),
        samples=np.array(list(map(len, waves))),
        starts=np.array([t for _, t, _ in windows]),
        owner=np.array([i for i, _, _ in windows]),
        audible=np.repeat([bool(len(n)) for _, _, n in windows], len(STYLES)),
    )
    return data


def variants(bank):
    # Repeat the fine-detail template four times to isolate the extra articulation hypotheses.
    return (bank, dict(bank, patterns=np.repeat(bank["patterns"][:: len(STYLES)], len(STYLES), axis=0)))


def run():
    bank = load()
    saved = {(r["kind"], r["query"], r["scope"]): r for r in rows(V3 / "predictions.csv")}
    summary = []
    examples = [r for r in rows(OLD / "queries.csv") if r["corpus"] == "eval"]
    prompts = sorted({r["target"] for r in examples})
    five = variants(prompt_bank(prompts, bank["selected"]))
    for r in examples:
        x = read_audio(ROOT / r["audio"])
        ranked = [[hit["label"] for hit in rank(x, b)] for b in five]
        key = ("prompt", Path(r["audio"]).name, "five")
        prev = saved.pop(key)
        summary.append(
            dict(
                kind=key[0],
                query=key[1],
                scope=key[2],
                truth=prev["truth"],
                sliding=int(prev["sliding"]),
                four_features=int(prev["program"]),
                detail=ranked[1].index(r["target"]) + 1,
                program=ranked[0].index(r["target"]) + 1,
                matches=" | ".join(Path(p).name for p in ranked[0]),
            )
        )
    scopes = {
        "expanded": set(bank["label"]),
        "regional": set(bank["label"][bank["zh"] != ""]),
        "practice_10": {k for k, v in zip(bank["label"], bank["zh"]) if v in COMMON},
    }
    models = variants(bank)
    for n, (kind, name, truth, exclude, wave) in enumerate(trials()):
        lists = [list(rank(wave, b, exclude=exclude)) for b in models]
        assert all(hit["group"] != exclude for result in lists for hit in result)
        for scope, choices in scopes.items():
            if truth not in choices:
                continue
            ranked = [[hit["label"] for hit in result if hit["label"] in choices] for result in lists]
            prev = saved.pop((kind, name, scope))
            assert prev["truth"] == truth
            summary.append(
                dict(
                    kind=kind,
                    query=name,
                    scope=scope,
                    truth=truth,
                    sliding=int(prev["sliding"]),
                    four_features=int(prev["program"]),
                    detail=ranked[1].index(truth) + 1,
                    program=ranked[0].index(truth) + 1,
                    matches=" | ".join(ranked[0][:5]),
                )
            )
        if n % 50 == 0:
            print(n, flush=True)
    assert not saved
    write(FOLDER / "predictions.csv", summary)
    metrics = report(summary)
    for method in ("detail", "four_features"):
        for row in report([dict(r, program=r[method]) for r in summary]):
            if row["method"] == "program":
                metrics.append(dict(row, method=method))
    write(FOLDER / "metrics.csv", metrics)
    print("Completed", len(summary))


if __name__ == "__main__":
    run()
