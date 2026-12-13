"""Additional real human check. Match the heard recording, with no species inference."""

from pathlib import Path

import numpy as np

from build import BASE, OUT, PROJECT, RATE, WINDOW, csv_rows, read_audio, unit, whistle, write_csv
from calibrate import background, score_background
from train import V1, cached, pair
from mockingbird.embeddings import BirdEncoder
from mockingbird.transfer import centered_scores, imitation_scores
from mockingbird.voice import bird_track, signature
from mockingbird.window_search import analyze, frames, load_sequence, prepare_search, score_search


def prompt_gallery(targets, training, encoder):
    base = dict(np.load(BASE / "transfer.npz"))
    seq = load_sequence(OUT, BASE / "transfer.npz")
    waves = [read_audio(PROJECT / t) for t in targets]
    index = {k: base[k] for k in ("gate", "intercept", "human_mean", "whistle_mean", "weights")}
    index["label"] = index["group"] = np.array(targets)
    index["corpus"] = np.repeat("eval", len(targets))
    features, vectors = zip(*(pair(x, encoder) for x in waves))
    index["features"] = np.stack(features)
    index["centered"] = unit(np.stack(vectors) - seq["centroid"])
    index["whistles"] = unit(
        np.stack([pair(whistle(x), encoder)[1] for x in waves]) - index["whistle_mean"]
    )
    index["offset"] = 0.5 * np.mean([centered_scores(q, v, index) for q, v in cached(training)], axis=0)
    blocks = [frames(x, encoder, whistle) for x in waves]
    gallery = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    gallery["samples"] = np.array(list(map(len, waves)))
    gallery["recording"] = np.arange(len(targets))
    gallery["owner"] = np.repeat(gallery["recording"], [len(b["starts"]) for b in blocks])
    gallery["centroid"] = seq["centroid"]
    gallery["centered"] = unit(gallery["vectors"] - seq["centroid"])
    gallery["whistles"] = unit(gallery["tones"] - index["whistle_mean"])
    gallery["features"] = np.stack(
        [
            signature(*bird_track(waves[i][t : t + WINDOW]))
            for i, t in zip(gallery["owner"], gallery["starts"])
        ]
    )
    gallery.update(weights=seq["weights"], beats=seq["beats"])
    samples = score_background(index, gallery, encoder, background(base, seq))
    pooled = np.concatenate(list(samples.values()))
    gallery.update(background_mean=np.nanmean(pooled, axis=0), background_sd=np.nanstd(pooled, axis=0))
    return index, gallery


def main():
    rows = csv_rows(V1 / "queries.csv")
    train = [r for r in rows if r["corpus"] in ("vis", "fg", "sk", "dev") and r["target"]]
    test = [r for r in rows if r["corpus"] == "eval"]
    assert {r["pcm16khz_sha256"] for r in train}.isdisjoint(r["pcm16khz_sha256"] for r in test)
    targets = sorted({r["target"] for r in test})
    assert len(targets) == 5 and len(test) == 51
    encoder = BirdEncoder()
    index, seq = prompt_gallery(targets, train, encoder)
    keep = np.ones(len(targets), bool)
    results = []
    for row in test:
        wave = read_audio(PROJECT / row["audio"])
        q = analyze(wave, RATE, encoder)
        query = prepare_search(wave, q, index, encoder)
        old = imitation_scores(q["descriptor"], q["vector"], index, keep)
        score = score_search(query, index, seq, keep)[0]

        def rank(s):
            return list(np.argsort(-s)).index(targets.index(row["target"])) + 1

        results.append(
            dict(
                query=Path(row["audio"]).name,
                prompt=Path(row["target"]).name,
                route=query["style"],
                previous=rank(old),
                sliding=rank(score),
            )
        )
    write_csv(OUT / "prompt_check.csv", results)
    for style in ["all", *sorted(set(r["route"] for r in results))]:
        group = [r for r in results if style == "all" or r["route"] == style]
        print(
            style,
            len(group),
            sum(r["previous"] == 1 for r in group),
            sum(r["sliding"] == 1 for r in group),
        )


if __name__ == "__main__":
    main()
