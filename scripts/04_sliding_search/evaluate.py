"""Compare the previous and automatic sliding search on identical inputs."""

import json
from collections import defaultdict

import numpy as np

from queries import examples, load_query, synthetic_input, voice_example
from build import BASE, PROJECT, OUT, csv_rows, write_csv, whistle
from train import measure
from mockingbird.embeddings import BirdEncoder
from mockingbird.retrieval import ranked_labels, read_audio
from mockingbird.transfer import COMMON, imitation_scores
from mockingbird.window_search import prepare_search, score_search, load_sequence


def cases(encoder):
    playback = {row["sound"]: row for row in csv_rows(OUT / "playback.csv")}
    for kind, name, label, group, path in examples():
        wave = read_audio(PROJECT / path)
        if kind == "whistle":
            wave = whistle(wave)
        yield kind, name, label, group, wave, load_query(kind, path, encoder), None
    for style in ("hum", "syllable"):
        for row in csv_rows(BASE / "held_out_birds.csv"):
            info = playback[row["sound"]]
            q, m = voice_example(info, style, encoder)
            yield style, row["sound"], row["label"], None, synthetic_input(info, style), q, m


def main():
    index = dict(np.load(BASE / "transfer.npz"))
    seq = load_sequence(OUT, BASE / "transfer.npz")
    encoder = BirdEncoder()
    labels = index["label"]
    scopes = {
        "expanded": np.ones(len(labels), bool),
        "regional": index["zh"] != "",
        "practice_10": np.isin(index["zh"], COMMON),
    }
    results = []
    by_method = defaultdict(list)
    for i, (kind, name, truth, group, wave, q, m) in enumerate(cases(encoder)):
        query = prepare_search(wave, q, index, encoder, melody_query=m)
        if i % 40 == 0:
            print(i, kind, query["style"], flush=True)
        for scope, mask in scopes.items():
            if truth not in labels[mask]:
                continue
            keep = mask.copy()
            if group is not None:
                keep &= index["group"] != group
            eligible = labels[keep]
            assert truth in eligible
            scores = {
                "previous": imitation_scores(q["descriptor"], q["vector"], index, keep),
                "sliding": score_search(query, index, seq, keep)[0],
            }
            for method, score in scores.items():
                order = [eligible[j] for j in ranked_labels(score, eligible)]
                result = dict(
                    kind=kind,
                    query=name,
                    truth=truth,
                    scope=scope,
                    method=method,
                    route=query["style"] if method == "sliding" else "",
                    rank=order.index(truth) + 1,
                    matches=" | ".join(order[:5]),
                )
                results.append(result)
                by_method[kind, scope, method].append(result)
    write_csv(OUT / "predictions.csv", results)
    summary = {}
    for (kind, scope, method), rows in by_method.items():
        metrics = measure(rows)
        metrics["macro_top1"] = float(
            np.mean(
                [
                    np.mean([r["rank"] == 1 for r in rows if r["truth"] == label])
                    for label in sorted({r["truth"] for r in rows})
                ]
            )
        )
        summary.setdefault(kind, {}).setdefault(scope, {})[method] = metrics
        print(kind, scope, method, metrics["n"], metrics["top1"], metrics["top3"], metrics["top5"])
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
