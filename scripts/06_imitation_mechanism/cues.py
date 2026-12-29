"""Post hoc check of which cues survive imitation, without matching templates."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mockingbird.imitation import ROOT, FOLDER, TERMS, describe_notes, events, track, similarities
from mockingbird.retrieval import read_audio


def win_rate(positive, other):
    """Average over every positive and negative recording pair, giving ties half a point."""
    a = positive[:, None, :]
    return ((a > other) + 0.5 * (a == other)).mean((0, 1))


def whole(path, human):
    hz, energy, valid, first, last = track(read_audio(ROOT / path), imitation=human)
    section = slice(first // 160, last // 160 + 1)
    notes = events(hz[section], energy[section], valid[section])
    return describe_notes(notes) if len(notes) else None


def compare(queries):
    """Compare each prompt with alternatives imitated by the same speaker."""
    by_speaker = defaultdict(list)
    for r in queries:
        if r["participant"] and r["target"]:
            by_speaker[r["corpus"], r["participant"]].append(r)
    refs = {}
    results = defaultdict(list)
    for (corpus, _), items in sorted(by_speaker.items()):
        paths = sorted({r["target"] for r in items})
        if len(paths) < 2:
            continue
        for path in paths:
            if path not in refs:
                refs[path] = whole(path, False)
        paths = [p for p in paths if refs[p] is not None]
        if len(paths) < 2:
            continue
        templates = np.stack([refs[p] for p in paths])
        wins = []
        exact, transfer = [], []
        labels = {r["target"]: r["label"] for r in items}
        for item in items:
            q = whole(item["audio"], True)
            if q is None or item["target"] not in paths:
                continue
            s = similarities(q, templates)
            k = paths.index(item["target"])
            other = np.delete(s, k, axis=0)
            wins.append(win_rate(s[[k]], other))
            if corpus == "birdvox":
                # Keep negatives identical while changing only the positive recording.
                same = np.array([labels[p] == item["label"] for p in paths])
                negatives = s[~same]
                same[k] = False
                if same.any() and len(negatives):
                    exact.append(win_rate(s[[k]], negatives))
                    transfer.append(win_rate(s[same], negatives))
        if wins:
            results[corpus].append(wins)
        if transfer:
            results["birdvox_exact"].append(exact)
            results["birdvox_other_recording"].append(transfer)
    for name, speakers in results.items():
        a = np.stack([np.mean(wins, axis=0) for wins in speakers])
        for term, values in zip(TERMS, a.T):
            yield dict(
                corpus=name,
                term=term,
                speakers=len(a),
                queries=sum(map(len, speakers)),
                win_rate=values.mean(),
                above_half=int((values > 0.5).sum()),
            )


if __name__ == "__main__":
    with (ROOT / "data/02_retrieval/v1/queries.csv").open(encoding="utf8") as f:
        summary = list(compare(csv.DictReader(f)))
    FOLDER.mkdir(exist_ok=True, parents=True)
    with (FOLDER / "cues.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(summary[0]))
        out.writeheader()
        out.writerows(summary)
    print("Saved", FOLDER / "cues.csv")
