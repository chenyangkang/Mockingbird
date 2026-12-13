"""Match human recordings to prompts and retain the original attributions."""
import csv
import io
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data/00_setup"
OUT = PROJECT / "data/02_retrieval/v1"
CUES = {"009": "Chicken cluck", "010": "Rooster crow", "011": "Duck quack",
        "012": "Goose honk", "013": "Turkey gobble", "019": "Wing flaps",
        "020": "Chirp or tweet", "021": "Crow caw", "022": "Owl hoot",
        "023": "Pigeon or dove coo"}


def record(path, corpus, label, cue, source, author, license, group):
    return dict(audio=str(path.relative_to(PROJECT)), corpus=corpus, label=label,
                cue=cue, source=source, author=author, license=license, group=group)


def assemble(queries, refs):
    names = sorted(refs)
    queries.sort()
    assert len(set(q[0] for q in queries)) == len(queries)
    return dict(refs=[refs[key] for key in names], queries=[q[0] for q in queries],
                targets=np.array([names.index(q[1]) for q in queries]),
                speakers=np.array([q[2] for q in queries]))


def paired(corpus):
    root = next(p for p in (DATA/corpus).iterdir() if p.is_dir())
    files = {p.name: p for p in root.rglob("*.wav")}
    queries, refs = [], {}
    if corpus in ("dev", "eval"):
        with next(root.glob("*.csv")).open(encoding="utf-8-sig") as f:
            next(f)
            for row in csv.DictReader(f):
                if row["Class"].strip() != "Birds":
                    continue
                ref = row["Items"].strip()
                refs[ref] = record(files[ref], corpus, "Bird sound", ref,
                                   "https://zenodo.org/records/17453307", "Garcia Sihuay et al.",
                                   "https://creativecommons.org/licenses/by-sa/4.0/", ref)
                for i in range(1, 4):
                    name = row[f"Query {i}"].strip()
                    if name:
                        queries.append((files[name], ref, ""))
    else:
        with (root/"original_recordings_license.csv").open(encoding="utf-8-sig") as f:
            credits = {r["filename"]: r for r in csv.DictReader(f)}
        with (root/"vocal_imitations.txt").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                name = row["imitation_filename"]
                if name[:3] not in CUES or row["included"] != "True":
                    continue
                ref = row["reference_filename"]
                credit = credits[ref]
                refs[ref] = record(files[ref], corpus, CUES[name[:3]], ref, credit["file_url"],
                                   credit["username"], "", credit["freesound_id"])
                queries.append((files[name], ref, corpus + "-" + row["participant_id"]))
    return assemble(queries, refs)


def mat(archive, member):
    return h5py.File(io.BytesIO(archive.extractfile(member).read()), "r")


def value(group, field, i):
    ds = group[field]
    obj = ds.file[ds[i, 0] if ds.shape[1] == 1 else ds[0, i]]
    a = obj[()].ravel()
    if obj.attrs.get("MATLAB_class") == b"char":
        return "".join(chr(int(c)) for c in a).strip()
    return int(a[0]) if len(a) == 1 else a


def birdvox():
    root = DATA/"birdvox"
    root.mkdir(exist_ok=True)
    with tarfile.open(DATA/"compressed_metadata.tar.xz") as t, mat(t, t.getmembers()[0]) as m:
        rec = m["meta/recordings"]
        ids = {value(rec, "id", i): i for i in range(rec["id"].size)}
        table = m["meta/imitations"]
        refs, queries = {}, []
        for i in range(100):
            assert value(table, "participant", i) == 0
            sid, xc = (value(table, k, i) for k in ("stimulusID", "xcID"))
            j = ids[xc]
            label, cue, author, lic = [value(rec, k, j) for k in ("en", "type", "rec", "lic")]
            refs[sid] = record(root/f"stimulus_{sid:03}.wav", "birdvox", label, cue,
                               f"https://xeno-canto.org/{xc}", author, "https:"+lic, str(xc))
            queries.append((root/f"imitation_{sid:03}.wav", sid, "birdvox-0"))
    return assemble(queries, refs)


def expanded_refs():
    sys.path.insert(0, str(PROJECT/"scripts/00_setup"))
    from fetch_gallery import selection, local_name
    from mockingbird.retrieval import read_audio, RATE
    refs = []
    for row in selection({r["group"] for r in birdvox()["refs"]}):
        group = row["base_filename"].split(".")[0][2:]
        label = row["title"].split(" (")[0].split(" ", 1)[1].strip()
        path = DATA/"multi"/local_name(row)
        refs.append(record(path, "multi", label, row["sci_name"], f"https://xeno-canto.org/{group}",
                           "MultimodalBirds", "https://zenodo.org/records/17633387", group))
    # Top two non-overlapping BirdNET windows for each recording.
    for xc, cue, starts in [(118417, "Call", (15, 31.5)), (76080, "Drumming", (18, 52.5))]:
        x = read_audio(DATA/f"woodpecker/XC{xc}.ogg")
        for start in starts:
            path = DATA/f"woodpecker/XC{xc}_{start}.wav"
            sf.write(path, x[int(start*RATE):int((start+3)*RATE)], RATE, subtype="FLOAT")
            refs.append(record(path, "commons", "Downy Woodpecker", cue, f"https://xeno-canto.org/{xc}",
                               "Jonathon Jongsma", "https://creativecommons.org/licenses/by-sa/3.0/", str(xc)))
    return refs


def sketch():
    """Keep label-prompted imitations out of the recording retrieval loss."""
    sys.path.insert(0, str(PROJECT/"scripts/00_setup"))
    from fetch_imitation_audio import SKETCH
    root = next((DATA/"sk").glob("interactiveaudiolab-*"))
    refs, queries, is_paired = {}, [], {}
    for folder, file in [("vocal_imitations", "vocal_imitations.csv"),
                         ("vocal_imitations_set2", "vocal_imitaitons_set2.csv")]:
        with (root/file).open(encoding="utf-8-sig", errors="replace") as f:
            for row in csv.DictReader(f):
                label = row["sound_label"]
                if label not in SKETCH or row["included"].lower() != "true":
                    continue
                ref, cue = SKETCH[label]
                paired_prompt = row["stimulus_type"] == "sound recording"
                assert (row["sound_recording"] == ref) if paired_prompt else not row["sound_recording"]
                query = root/folder/"included"/row["filename"]
                if query.parent != root/folder/"included":
                    raise ValueError(query)
                # The release rounds set 2 IDs. Group both sets at that coarser precision.
                speaker = "sk-" + format(float(row["participant_id"]), ".2e")
                refs[ref] = record(root/"sound_recordings"/ref, "sk", cue, ref,
                                   "https://zenodo.org/records/1251982", "Cartwright and Pardo", "", ref)
                is_paired[query] = paired_prompt
                queries.append((query, ref, speaker))
    block = assemble(queries, refs)
    block["paired"] = np.array([is_paired[q] for q in block["queries"]])
    return block
