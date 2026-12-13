"""Download three-second MultimodalBirds clips and two Commons recordings."""
from collections import defaultdict
import csv
import hashlib
import subprocess

from fetch_imitation_audio import ROOT, run, tasks_for

METADATA = ROOT/"multi/multimodalbirds/metadata/multimodal_bird_info.csv"
CHECKSUMS = {76080: "cf5145705c3a8c6688c8f052f42245c56f1f9b68e9f9163be3df14cceec97ba6",
             118417: "0e5c040895d7e3e88c466de71d73f6da49d17d27c1ea684be7a9d2354793c3ec"}


def woodpecker(xc):
    path = ROOT/f"woodpecker/XC{xc}.ogg"
    path.parent.mkdir(parents=True, exist_ok=True)
    name = "Picoides_pubescens_-_Downy_Woodpecker_" + ("-_" if xc == 76080 else "") + f"XC{xc}.ogg"
    key = hashlib.md5(name.encode()).hexdigest()
    url = f"https://upload.wikimedia.org/wikipedia/commons/{key[0]}/{key[:2]}/{name}"
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == CHECKSUMS[xc]:
        return
    temp = path.with_suffix(".part")
    subprocess.run(["curl", "--retry", "4", "--retry-all-errors", "--max-time", "120",
                    "-fsSL", url, "-o", str(temp)], check=True)
    if hashlib.sha256(temp.read_bytes()).hexdigest() != CHECKSUMS[xc]:
        raise ValueError(path)
    temp.replace(path)


def selection(blocked, count=4):
    by_species = defaultdict(list)
    with METADATA.open() as f:
        for row in csv.DictReader(f):
            if row["data_type"] != "sound" or row["for_test"] != "False":
                continue
            if row["base_filename"].split(".")[0][2:] not in blocked:
                by_species[row["ebird_code"]].append(row)
    for code in sorted(by_species):
        candidates = sorted(by_species[code], key=lambda r: -float(r["BirdNet_score"]))
        unique = {}
        for row in candidates:
            unique.setdefault(row["base_filename"], row)
        rows = list(unique.values())[:count]
        if len(rows) < count:
            rows.extend([r for r in candidates if r not in rows][:count-len(rows)])
        yield from rows


def local_name(row):
    return "multimodalbirds/" + row["data_path"] + "/" + row["filename"] + ".wav"


def main():
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"02_retrieval"))
    from catalog import birdvox
    blocked = {r["group"] for r in birdvox()["refs"]}
    for xc in CHECKSUMS:
        woodpecker(xc)
    run(tasks_for("multi", lambda s: s.endswith("/metadata/multimodal_bird_info.csv")), 1)
    names = {local_name(r) for r in selection(blocked)}
    targets = list(tasks_for("multi", names.__contains__))
    if len(targets) != len(names):
        raise ValueError("Missing ZIP members")
    run(targets, 6)


if __name__ == "__main__":
    main()
