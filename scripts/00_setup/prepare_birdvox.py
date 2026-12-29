"""Check the published BirdVox sample and export paired WAV files locally."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"02_retrieval"))
from catalog import DATA, birdvox, mat, value

CHECKSUMS = {
    "compressed_example_data.tar.xz": "99a24ec0f9d4307c6f65500f9be5be1120033fb36955f9d188851e5bf5a254ab",
    "compressed_metadata.tar.xz": "cdac977a5fb76d543ced93d11f2a6b65e6f76efadb2a5d4ed50282c1275774c3",
}


def main(stimuli_only=False):
    keys = ('stimulus',) if stimuli_only else ('imitation', 'stimulus')
    DATA.mkdir(parents=True, exist_ok=True)
    for name, expected in CHECKSUMS.items():
        path = DATA/name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            url = "https://raw.githubusercontent.com/BirdVox/oudyk_vihar2019/master/data/" + name
            temp = path.with_suffix(".part")
            subprocess.run(["curl", "--retry", "4", "--retry-all-errors", "-fsSL", url,
                            "-o", str(temp)], check=True)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected BirdVox archive checksum for {name}")
            temp.replace(path)
    catalog = birdvox()
    with tarfile.open(DATA/"compressed_example_data.tar.xz", mode="r|xz") as t, mat(t, next(iter(t))) as m:
        table = m["imitations"]
        assert table["stimulusID"].size == len(catalog["refs"])
        for i in range(table["stimulusID"].size):
            sid = value(table, "stimulusID", i)
            assert value(table, "participant", i) == 0
            assert str(value(table, "xcID", i)) == catalog["refs"][sid-1]["group"]
            for key in keys:
                path = DATA/"birdvox"/f"{key}_{sid:03}.wav"
                sf.write(path, value(table, key+"Audio", i), value(table, "fs", i), subtype="FLOAT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stimuli-only", action="store_true", help="Export bird sounds only")
    main(parser.parse_args().stimuli_only)
