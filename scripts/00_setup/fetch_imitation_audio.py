"""Fetch selected, checksum-verified members of pinned Zenodo ZIP files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import struct
import subprocess
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]/"data/00_setup"
# Record, file name, central directory start and archive length.
SOURCES = {
    "dev": ("17453307", "DEVDataset.zip", 239831939, 240154937),
    "eval": ("17453307", "EVALDataset.zip", 209894138, 210218132),
    "fg": ("3538534", "Fine-grained_VocalImitationSet.zip", 419051176, 419385558),
    "vis": ("1340763", "VocalImitationSet_v1.1.3.zip", 7584738728, 7587649790),
    "sk": ("1251982", "interactiveaudiolab%2FVocalSketchDataSet-1.1.2.zip", 4639271363, 4642006282),
    "multi": ("17633387", "multimodalbirds.zip", 7922737232, 7938273487),
}


def download(url, start, end):
    for attempt in range(6):
        p = subprocess.run(["curl", "-fsSL", "--max-time", "120", "--connect-timeout", "15",
                            "--range", f"{start}-{end-1}", url], capture_output=True)
        if p.returncode == 0 and len(p.stdout) == end-start:
            return p.stdout
        time.sleep(60 if b"429" in p.stderr else 2**attempt)
    raise OSError(f"Failed to retrieve {url} bytes {start}-{end}")


SKETCH = {
    "birds chirping": ("birds_chirping.wav", "Chirp or tweet"),
    "chickens": ("chickens_clucking.wav", "Chicken cluck"),
    "crow": ("crow_cawing.wav", "Crow caw"),
    "duck": ("duck_quacking.wav", "Duck quack"),
    "owl": ("owl_hooting.wav", "Owl hoot"),
    "rooster": ("rooster_calling.wav", "Rooster crow"),
    "woodpecker": ("woodpecker_pecking.wav", "Woodpecker pecking"),
}


def wanted(name):
    if "VocalSketchDataSet-" in name:
        leaf = Path(name).name
        return (leaf in ("sound_recordings.csv", "vocal_imitations.csv", "vocal_imitaitons_set2.csv", "README.md")
                or leaf in {x[0] for x in SKETCH.values()}
                or ("/included/" in name and leaf.split(" - ")[0] in SKETCH))
    if name.startswith("__MACOSX/") or Path(name).name.startswith("."):
        return False
    if name.endswith((".csv", ".txt", ".md")):
        return "survey" not in name
    return (name.endswith(".wav") and "/excluded/" not in name and "/non_reference/" not in name
            and any(k in name for k in ("/Birds/", "_Bird_", "_Fowl_")))


def retrieve(task):
    url, info, path, start = task
    if path.exists() and zlib.crc32(path.read_bytes()) == info.CRC:
        return
    size = info.compress_size + 30 + len(info.orig_filename.encode()) + 256
    raw = b"".join(download(url, start+i, start+min(i+450000, size))
                   for i in range(0, size, 450000))
    if not raw.startswith(b"PK\x03\x04"):
        raise ValueError(path)
    n, m = struct.unpack_from("<HH", raw, 26)
    pos = 30+n+m
    data = raw[pos:pos+info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"Corrupt file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(path.name, flush=True)


def tasks_for(key, select=wanted):
    record, archive, offset, size = SOURCES[key]
    url = f"https://zenodo.org/records/{record}/files/{archive}"
    directory = ROOT/(key+".directory")
    if not directory.exists():
        directory.write_bytes(b"".join(download(url, i, min(i+300000, size))
                                       for i in range(offset, size, 300000)))
    with zipfile.ZipFile(directory) as z:
        for info in z.infolist():
            if select(info.filename):
                path = ROOT/key/info.filename
                if (ROOT/key).resolve() not in path.resolve().parents:
                    raise ValueError(path)
                yield url, info, path, offset + info.header_offset


def run(tasks, workers):
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(retrieve, task) for task in tasks]):
            if job.exception():
                print(job.exception(), flush=True)
                errors.append(job.exception())
    if errors:
        raise RuntimeError(f"{len(errors)} failures. Run again to resume.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", nargs="+", choices=["dev","eval","fg","vis","sk"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    tasks = [task for k in args.sets for task in tasks_for(k)]
    tasks.sort(key=lambda t: (t[2].suffix.lower() == ".wav", "Queries" in t[2].parts or "included" in t[2].parts))
    run(tasks, args.workers)
