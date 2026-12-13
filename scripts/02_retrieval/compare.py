"""Independent comparisons with the original Transformer and a contrastive projection."""
import hashlib

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from catalog import PROJECT


def contrastive(train, tests, seed=42):
    """Learn a shared projection between the two audio domains on the auxiliary sets."""
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    q = torch.tensor(np.vstack([d["em"][d["paired"]] for d in train]), dtype=torch.float32)
    r = torch.tensor(np.vstack([d["er"] for d in train]), dtype=torch.float32)
    offsets = np.cumsum([0] + [len(d["refs"]) for d in train])
    target = torch.tensor(np.concatenate([d["targets"][d["paired"]]+i for d, i in zip(train, offsets)]))
    mean = torch.cat([q, r]).mean(0)
    model = nn.Sequential(nn.Dropout(.25), nn.Linear(1024, 128, bias=False))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.05)

    def project(x):
        return F.normalize(model(x-mean))

    # Each unique reference occurs once in the denominator.
    for _ in range(40):
        loss = F.cross_entropy(project(q) @ project(r).T / .09, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return [(project(torch.from_numpy(d["em"])) @ project(torch.from_numpy(d["er"])).T).numpy()
                for d in tests]


def original(bv, scores, measure):
    """Restrict both methods to the same three shared species and identical queries."""
    from mockingbird.inference import load_artifact, predict_audio
    from mockingbird.retrieval import resample
    from mockingbird.config import SAMPLE_RATE
    path = PROJECT/"artifacts/mockingbird_sequence.pt"
    raw = path.read_bytes()
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if digest != "212121be2e0f5ccb21c3b43e5a31ad89a772e7af":
        return {"status": "Original checkpoint unavailable"}
    artifact = load_artifact(path)
    names = np.array(artifact["class_names"])
    labels = np.array([r["label"] for r in bv["refs"]])
    y = labels[bv["targets"]]
    keep = np.isin(y, names)
    preds = []
    for path in np.array(bv["queries"])[keep]:
        x, sr = sf.read(path, dtype="float32")
        audio = np.asarray(x)
        result = predict_audio(resample(audio, sr, SAMPLE_RATE), SAMPLE_RATE, artifact, len(names))
        values = {p["label"]: p["probability"] for p in result["predictions"]}
        if len(values) != len(names):
            raise ValueError("Incomplete original predictions")
        preds.append([values[n] for n in names])
    base, idx = np.isin(names, labels), np.isin(labels, names)
    report = {"species": names[base].tolist(), "n": int(keep.sum())}
    report["transformer"] = measure(np.asarray(preds)[:, base], names[base], y[keep])
    group = np.array([r["group"] for r in bv["refs"]])
    mask = group[None, :] != group[bv["targets"], None]
    for name, s in scores.items():
        report[name] = measure(np.where(mask, s, -np.inf)[keep][:, idx], labels[idx], y[keep])
    return report
