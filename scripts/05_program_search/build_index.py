"""Compile the search index from pinned public files, independent of earlier fits."""

import hashlib
import sys
import numpy as np
import soundfile as sf

from library import ROOT, rows, read_audio
from calibrate_rules import surrogate
from mockingbird.retrieval import RATE
from mockingbird.sound_rules import traits, stack, votes
from mockingbird.rule_matcher import INDEX, KEYS

sys.path.insert(0, str(ROOT / "scripts/02_retrieval"))
sys.path.insert(0, str(ROOT / "scripts/03_global_search"))
from catalog import paired
from collect import location


def unpack(item, dest):
    import av

    src = location(item)
    if hashlib.sha256(src.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Source changed: {src.name}")
    converter = av.AudioResampler(format="flt", layout="mono", rate=RATE)
    chunks = []
    with av.open(str(src), options={"protocol_whitelist": "file"}) as media:
        for frame in media.decode(audio=0):
            chunks.extend(f.to_ndarray().ravel() for f in converter.resample(frame))
        chunks.extend(f.to_ndarray().ravel() for f in converter.resample(None))
    dest.parent.mkdir(exist_ok=True, parents=True)
    sf.write(dest, np.concatenate(chunks), RATE, subtype="FLOAT")


def build():
    metadata = rows(ROOT / "resources/configs/program_sources.csv")
    asia = {r["observation"]: r for r in rows(ROOT / "resources/configs/china_recordings.csv")}
    controls = {}
    for path in paired("dev")["queries"]:
        wave = read_audio(path)
        controls.setdefault(hashlib.sha256(wave.astype("<f4").tobytes()).digest(), wave)
    unrelated = [traits(x, True) for x in controls.values()]
    ref = []
    for i, r in enumerate(metadata):
        path = ROOT / r["audio"]
        if r["corpus"] == "inat":
            unpack(asia[r["group"].removeprefix("inat-")], path)
        x = read_audio(path)
        ref.append(traits(x, False))
        if r["control"] == "1":
            unrelated.append(traits(surrogate(x, i), True))
    data = stack(ref)
    assert len(unrelated) == 151
    bias = np.mean([votes(q, data, KEYS) for q in unrelated], axis=0)
    fields = ("audio", "label", "zh", "group", "source", "author", "license")
    out = {k: np.array([r[k] for r in metadata]) for k in fields}
    # Clarity masks pitch direction when the audio has no measurable tone.
    out.update({k: data[k] for k in (*KEYS, "clarity")})
    staging = INDEX.with_suffix(".building.npz")
    np.savez_compressed(staging, **out, keys=KEYS, bias=bias)
    staging.replace(INDEX)
    print("Compiled", len(ref), "recordings from", len(set(out["label"])), "species in", INDEX)


if __name__ == "__main__":
    build()
