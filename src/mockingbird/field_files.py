"""Decode pinned field recordings for either rule-based index."""

import hashlib

import numpy as np
import soundfile as sf

from .retrieval import RATE


def unpack(item, dest, src):
    import av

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
