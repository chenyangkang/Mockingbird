"""Select one three-second reference per observation, with exact provenance."""
from collections import Counter, defaultdict
import csv
import json
import hashlib
import av

import numpy as np
import soundfile as sf

from collect import ROOT, PROJECT, location
from mockingbird.retrieval import RATE, describe
from mockingbird.embeddings import BirdEncoder

OUT = ROOT/"model"
# BirdNET 2.4 predates the merger of Japanese and Cinereous tits.
ALIASES = {"Parus cinereus": ["Parus minor"]}
ENGLISH = {"Parus cinereus": "Asian Tit"}


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def decode(path):
    resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
    parts = []
    with av.open(str(path), options={"protocol_whitelist": "file"}) as media:
        for frame in media.decode(audio=0):
            parts.extend(out.to_ndarray().ravel() for out in resampler.resample(frame))
        parts.extend(out.to_ndarray().ravel() for out in resampler.resample(None))
    return np.concatenate(parts)


def select(x, ids, encoder):
    if len(x) < RATE:
        raise ValueError("Recording shorter than one second")
    if len(x) < 3*RATE:
        x = np.pad(x, (0, 3*RATE-len(x)))
    count = min(32, int(np.ceil((len(x)-3*RATE)/(1.5*RATE))) + 1)
    best = None
    starts = list(np.linspace(0, len(x)-3*RATE, count, dtype=int))
    for start in starts:
        clip = x[start:start+3*RATE]
        if np.max(np.abs(clip)) < 1e-5 or not np.isfinite(clip).all():
            continue
        _, logits = encoder.encode(clip)
        score = float(max(logits[ids]))
        rank = 1 + int((logits > score).sum())
        if best is None or score > best["score"]:
            best = dict(score=score, rank=rank, start=int(start), clip=clip)
    if best is None:
        raise ValueError("No audible window")
    if -6 < best["score"] < 0 and len(x) > 3*RATE:
        # Refine the strongest borderline phrase on a quarter-second grid.
        center = round(best["start"] / (RATE/4)) * (RATE//4)
        for start in range(center-RATE, center+RATE+1, RATE//4):
            if start < 0 or start+3*RATE > len(x) or start in starts:
                continue
            clip = x[start:start+3*RATE]
            _, logits = encoder.encode(clip)
            score = float(max(logits[ids]))
            if score > best["score"]:
                best = dict(score=score, rank=1+int((logits > score).sum()), start=start, clip=clip)
    return best


def prepare(item, encoder, lookup):
    path = location(item)
    if not path.exists():
        return
    audio = ROOT/"windows"/f"{item['sound']}.wav"
    meta = audio.with_suffix(".json")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if "sha256" in item and item["sha256"] != checksum:
        raise RuntimeError(f"Changed recording {path}")
    if meta.exists() and audio.exists():
        row = json.loads(meta.read_text())
        if (row.get("decoder") == av.__version__ and row["sha256"] == checksum
                and row["scientific"] == item["scientific"]
                and (row.get("refined") or not -6 < row["score"] < 0)):
            return {**item, **row, "refined": True}
    name = item["scientific"]
    key = item["birdnet"] or name
    ids = [lookup[n] for n in [key]+ALIASES.get(name, [])]
    en = ENGLISH.get(name, encoder.labels[ids[0]].split("_", 1)[1])
    best = select(decode(path), ids, encoder)
    clip = best.pop("clip")
    describe(clip)
    audio.parent.mkdir(parents=True, exist_ok=True)
    sf.write(audio, clip, RATE, subtype="FLOAT")
    row = {**item, **best, "refined": True, "decoder": av.__version__, "sha256": checksum, "label": en,
           "pcm": hashlib.sha256(clip.astype("<f4").tobytes()).hexdigest(),
           "audio": str(audio.relative_to(PROJECT))}
    meta.write_text(json.dumps(row, ensure_ascii=False))
    return row


def process(items, encoder):
    lookup = {name.split("_")[0]:i for i, name in enumerate(encoder.labels)}
    rows = []
    for item in items:
        try:
            row = prepare(item, encoder, lookup)
            if row:
                rows.append(row)
                print(row["zh"], row["sound"], round(row["score"], 2), row["rank"], flush=True)
        except (ValueError, sf.LibsndfileError, av.error.FFmpegError) as exc:
            print("Skipped", item["sound"], exc, flush=True)
    return rows


def choose(rows, maximum=4):
    chosen, counts, hashes, observations = [], Counter(), set(), set()
    observers = defaultdict(set)
    for row in sorted(rows, key=lambda r:(r["rank"], -r["score"])):
        label = row["label"]
        if row["pcm"] in hashes or row["observation"] in observations or counts[label] >= maximum:
            continue
        if row["author"] in observers[label]:
            continue
        if row["rank"] > 5 or row["score"] < -3.0:
            continue
        observers[label].add(row["author"])
        chosen.append(row)
        counts[label] += 1
        hashes.add(row["pcm"])
        observations.add(row["observation"])
    return chosen


if __name__ == "__main__":
    encoder = BirdEncoder()
    rows = process(json.loads((ROOT/"downloaded.json").read_text()), encoder)
    chosen = choose(rows)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/"screening.csv", rows)
    write_csv(OUT/"china_gallery.csv", chosen)
    print(len(chosen), "windows", len(set(r["label"] for r in chosen)), "species")
