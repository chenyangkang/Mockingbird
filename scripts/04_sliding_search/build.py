"""Reopen full source recordings and cache all windows for each recording."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_global_search"))
from collect import PROJECT, location
from prepare import OUT as BASE, ALIASES, decode, write_csv
from train import csv_rows, whistle
from mockingbird.embeddings import BirdEncoder
from mockingbird.retrieval import RATE, read_audio, unit
from mockingbird.window_search import frames, WINDOW, HOP

OUT = PROJECT / "data/04_sliding_search/v1"


def archive(row):
    """Save a lossless mono playback copy at the model sample rate."""
    dest = OUT / "full" / f"{row['sound']}.wav"
    if not dest.exists():
        src = location(row)
        if hashlib.sha256(src.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(src)
        x = decode(src)
        sf.write(dest, x, RATE, subtype="FLOAT")
    return dest


def reference(index, i, rows, lookup):
    group = index["group"][i]
    corpus = index["corpus"][i]
    path = PROJECT / index["audio"][i]
    ids = []
    if corpus == "inat":
        item = rows[group]
        path = archive(item)
        sci = item["scientific"]
        ids = [lookup[n] for n in [item["birdnet"] or sci] + ALIASES.get(sci, [])]
    elif corpus == "commons":
        path = path.with_name(f"XC{group}.ogg")
        ids = [lookup["Dryobates pubescens"]]
    return path, ids


def build():
    index = dict(np.load(BASE / "transfer.npz"))
    rows = {"inat-" + r["observation"]: r for r in csv_rows(BASE / "china_gallery.csv")}
    held = csv_rows(BASE / "held_out_birds.csv")
    assert {r["sha256"] for r in held}.isdisjoint(r["sha256"] for r in rows.values())
    (OUT / "full").mkdir(parents=True, exist_ok=True)
    (OUT / "cache").mkdir(exist_ok=True)
    prompts = []
    for r in held:
        dest = archive(r)
        prompts.append(
            dict(
                sound=r["sound"],
                full=str(dest.relative_to(PROJECT)),
                seconds=sf.info(dest).duration,
                excerpt_start=int(r["start"]) / RATE,
            )
        )
    write_csv(OUT / "playback.csv", prompts)
    print("Full test and practice recordings", len(prompts), flush=True)
    encoder = BirdEncoder()
    lookup = {label.split("_")[0]: j for j, label in enumerate(encoder.labels)}
    use = ~np.isin(
        index["label"],
        np.unique(np.load(PROJECT / "data/02_retrieval/v1/public_examples.npz")["bird_label"]),
    )
    use &= index["corpus"] != "inat"
    mean = index["embeddings"][use].mean(0)
    assert np.allclose(unit(index["embeddings"] - mean), index["centered"], atol=1e-5)
    manifest, pieces, owners, paths = [], [], [], {}
    for i in range(len(index["label"])):
        path, ids = reference(index, i, rows, lookup)
        relative = str(path.relative_to(PROJECT))
        if relative in paths:
            owners.append(paths[relative])
            continue
        paths[relative] = i
        owners.append(i)
        x = read_audio(path)
        key = hashlib.sha256(x.astype("<f4").tobytes() + str((WINDOW, HOP, ids)).encode()).hexdigest()
        cached = OUT / "cache" / (key + ".npz")
        if not cached.exists():
            block = frames(x, encoder, whistle, ids)
            np.savez_compressed(cached, **block)
        with np.load(cached) as z:
            block = dict(z)
        if not block["audible"].any():
            raise ValueError(path)
        pieces.append(block)
        manifest.append(
            dict(
                owner=i,
                group=index["group"][i],
                label=index["label"][i],
                corpus=index["corpus"][i],
                audio=relative,
                samples=len(x),
                windows=len(block["starts"]),
                seconds=len(x) / RATE,
            )
        )
        if i % 50 == 0:
            print(i, sum(r["windows"] for r in manifest), flush=True)
    write_csv(OUT / "sources.csv", manifest)
    data = {k: np.concatenate([item[k] for item in pieces]) for k in pieces[0]}
    data["owner"] = np.repeat([r["owner"] for r in manifest], [r["windows"] for r in manifest])
    data["recording"] = np.array(owners)
    by_id = {r["owner"]: r for r in manifest}
    data["source"] = np.array([by_id[i]["audio"] for i in owners])
    data["samples"] = np.array([by_id[i]["samples"] for i in owners])
    data["centroid"] = mean
    data["centered"] = unit(data.pop("vectors") - mean)
    data["whistles"] = unit(data.pop("tones") - index["whistle_mean"])
    data["fingerprint"] = hashlib.sha256((BASE / "transfer.npz").read_bytes()).hexdigest()
    np.savez_compressed(OUT / "staged.npz", **data)
    (OUT / "staged.npz").replace(OUT / "sequences.npz")
    print("Full library", len(manifest), len(data["starts"]), flush=True)


if __name__ == "__main__":
    build()
