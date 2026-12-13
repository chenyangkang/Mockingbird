"""Train the reference calibration without BirdVox and evaluate transfer."""
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression

from prepare import OUT, ROOT, PROJECT, write_csv, choose
from mockingbird.embeddings import BirdEncoder
from mockingbird.retrieval import (RATE, unit, ranked_labels, read_audio, similarities, describe)
from mockingbird.transfer import COMMON, centered_scores, transferable_scores, imitation_scores

V1 = PROJECT/"data/02_retrieval/v1"


def csv_rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def cached(queries):
    for row in queries:
        with np.load(V1/"features"/(row["pcm16khz_sha256"]+".npz")) as z:
            yield z["acoustic"], z["embedding"]


def pair(x, encoder):
    acoustic, active = describe(x)
    return acoustic, encoder.encode(active)[0]


def build(rows, calibration, encoder):
    old = dict(np.load(V1/"reference_index.npz", allow_pickle=False))
    keep = old["gallery"] == "species"
    index = {k:v[keep] for k,v in old.items() if k not in ("gallery", "weights")}
    n = len(index["label"])
    # Keep the entire BirdVox species panel and the expansion out of these fits.
    withheld = old["label"][old["gallery"]=="songs"]
    background = ~np.isin(index["label"], withheld)
    field = index["embeddings"][background]
    mean = field.mean(0)
    features, embeddings = zip(*(pair(read_audio(PROJECT/r["audio"]), encoder) for r in rows))
    index["features"] = np.vstack([index["features"], features])
    index["embeddings"] = np.vstack([index["embeddings"], embeddings])
    for key in ("label", "author", "license", "audio", "source"):
        index[key] = np.concatenate([index[key], [r[key] for r in rows]])
    index["group"] = np.concatenate([index["group"], ["inat-"+str(r["observation"]) for r in rows]])
    index["corpus"] = np.concatenate([index["corpus"], ["inat"]*len(rows)])
    index["zh"] = np.array([""]*n + [r["zh"] for r in rows])
    cues = [f'{r["scientific"]} · {r["region"]}' for r in rows]
    index["cue"] = np.concatenate([index["cue"], cues])
    assert not set(index["label"][:n]) & set(index["label"][n:])
    index["centered"] = unit(index["embeddings"] - mean)
    # These 14 coefficients were fitted on 624 pairs in the v1 evaluation fit.
    # The v1 app refit also included BirdVox. Do not use that refit here.
    index["weights"] = np.load(V1/"public_examples.npz")["bird_weights"]
    features = list(cached(calibration))
    human = np.stack([v for _,v in features])
    index["human_mean"] = human.mean(0)
    gate = LogisticRegression(C=10., class_weight="balanced", max_iter=500)
    gate.fit(np.vstack([human,field]), [1]*len(human)+[0]*len(field))
    index["gate"], index["intercept"] = gate.coef_[0], gate.intercept_[0]
    # Estimate how often a reference sounds like an arbitrary human query.
    baseline = np.mean([centered_scores(q,v,index) for q,v in features], axis=0)
    index["offset"] = .5 * baseline
    # Generate a common whistle register for all references. The mean is fixed
    # by the original field library, independent of BirdVox and the new species.
    whistle_emb = np.stack([pair(whistle(read_audio(PROJECT/p)), encoder)[1] for p in index["audio"]])
    index["whistle_mean"] = whistle_emb[:n][background].mean(0)
    index["whistles"] = unit(whistle_emb-index["whistle_mean"])
    return index


def whistle(x):
    """Diagnostic only. Preserve the amplitude envelope and relative pitch of a field recording."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x,256), 512)[::160]
    spectrum = abs(np.fft.rfft(frames * np.hanning(512), n=1024))[:, 18:470]
    peak = np.log2(np.argmax(spectrum, 1) + 18.)
    loud = ndimage.gaussian_filter1d(spectrum.max(1), 1.)
    loud /= loud.max() + 1e-9
    on = loud > .15
    pitch = ndimage.median_filter(peak, 5)
    hz = 1350 * 2**np.clip(pitch-np.median(pitch[on]), -1., 1.)
    # Slow the phrase and remove the original pitch range, harmonics and timbre.
    t = np.linspace(0, len(hz)-1, int(len(x)*1.2))
    phase = 2*np.pi*np.cumsum(np.interp(t,np.arange(len(hz)),hz))/RATE
    return (np.sin(phase)*np.interp(t,np.arange(len(hz)),loud)).astype("f")


def measure(rows):
    ranks = np.array([r["rank"] for r in rows])
    return dict(n=len(ranks), top1=int(sum(ranks==1)), top3=int(sum(ranks<=3)),
                top5=int(sum(ranks<=5)), mrr=float(np.mean(1/ranks)))


def predict(index, queries, scopes):
    labels = index["label"]
    predictions = []
    for name, truth, group, (acoustic, emb) in queries:
        raw = similarities(acoustic,index["features"],index["embeddings"] @ emb) @ index["weights"]
        calibrated = transferable_scores(acoustic,emb,index)
        for scope,mask in scopes.items():
            keep = mask & (index["group"] != group)
            ids = np.flatnonzero(keep)
            scores = {"original": raw[keep], "calibrated": calibrated[keep],
                      "transfer": imitation_scores(acoustic,emb,index,keep)}
            assert truth in labels[ids]
            for method, values in scores.items():
                ordered = [labels[ids[i]] for i in ranked_labels(values,labels[ids])]
                predictions.append(dict(query=name, truth=truth, method=method, scope=scope,
                                        rank=ordered.index(truth)+1, matches=" | ".join(ordered[:5])))
    return predictions


def summary(rows):
    out = {}
    for scope in sorted({r["scope"] for r in rows}):
        out[scope] = {m:measure([r for r in rows if r["method"]==m and r["scope"]==scope])
                      for m in ["original","calibrated","transfer"]}
    return out


def main():
    encoder = BirdEncoder()
    gallery = csv_rows(OUT/"china_gallery.csv")
    all_queries = csv_rows(V1/"queries.csv")
    train = [r for r in all_queries if r["corpus"] in ("vis","fg","sk","dev") and r["target"]]
    test = [r for r in all_queries if r["corpus"]=="birdvox"]
    assert len(train)==624 and len(test)==100
    assert not {r["pcm16khz_sha256"] for r in train} & {r["pcm16khz_sha256"] for r in test}
    print("Calibrating", len(gallery), flush=True)
    index = build(gallery, train, encoder)
    labels = index["label"]
    east = index["corpus"]=="inat"
    world = np.ones(len(labels), bool)
    data = np.load(V1/"public_examples.npz")
    assert [r["audio"] for r in test] == data["bird_audio"].tolist()
    queries = [(Path(r["audio"]).name, r["label"], group, pair_)
               for r,group,pair_ in zip(test,data["bird_group"],cached(test))]
    preds = predict(index, queries, {"original_134":~east, "expanded":world})
    report = dict(fit_queries=len(train), species=len(set(labels)), references=len(labels),
                  added_species=len(set(labels[east])), added_clips=int(east.sum()),
                  region_counts=dict(Counter(r["region"] for r in gallery)), human=summary(preds))
    assert report["human"]["original_134"]["original"]["top1"] == 13
    write_csv(OUT/"human_predictions.csv", preds)
    print(report, flush=True)
    # Reserve additional clips from observers absent for that species. No evaluation
    # recording participates in the library, centering or calibration.
    screening = csv_rows(OUT/"screening.csv")
    for r in screening:
        r.update(score=float(r["score"]), rank=int(r["rank"]))
    observers = {(r["label"],r["author"]) for r in gallery}
    used = {r["pcm"] for r in gallery}
    held = [r for r in choose(screening,maximum=len(screening)) if r["pcm"] not in used
            and (r["label"],r["author"]) not in observers and r["label"] in labels[east]]
    write_csv(OUT/"held_out_birds.csv", held)
    for control in ("whistle","field"):
        cases = []
        for r in held:
            x = read_audio(PROJECT/r["audio"])
            vectors = pair(whistle(x) if control=="whistle" else x, encoder)
            cases.append((r["sound"], r["label"], "", vectors))
        trials = predict(index, cases, {"expanded":world, "regional":east})
        common = np.isin(index["zh"], COMMON)
        residents = [r for r in cases if r[1] in labels[common]]
        trials += predict(index, residents, {"practice_10":common})
        write_csv(OUT/(control+"_predictions.csv"),trials)
        bulbul = [r for r in trials if r["truth"]=="Light-vented Bulbul"]
        report[control] = dict(species=len(set(r["label"] for r in held)),
                               all=summary(trials),bulbul=summary(bulbul))
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(OUT/"ready.npz", **index)
    (OUT/"ready.npz").replace(OUT/"transfer.npz")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
