"""Train on public imitations. Keep evaluation fits separate from local app refits."""
import csv
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from compare import contrastive, original
from catalog import PROJECT, OUT, birdvox, paired, expanded_refs, sketch
from extract import BirdEncoder, get_all
from mockingbird.retrieval import FEATURES, fit_ranker, ranked_labels, similarities


def compute(data, encoder):
    q, em, logits, hashes = get_all(data["queries"], encoder)
    r, er, _, rh = get_all([PROJECT/i["audio"] for i in data["refs"]], encoder)
    assert not set(hashes) & set(rh)
    # Repeated BirdVox stimuli can have independent imitations.
    unique = {}
    for i, code in enumerate(rh):
        j = unique.setdefault(code, i)
        assert data["refs"][i]["group"] == data["refs"][j]["group"]
    first = list(unique.values())
    data["refs"] = [data["refs"][j] for j in first]
    r, er = r[first], er[first]
    y = np.array([first.index(unique[rh[j]]) for j in data["targets"]])
    assert len(set(zip(hashes, y))) == len(set(hashes))
    keep = np.sort(np.unique(hashes, return_index=True)[1])
    data["paired"] = data.get("paired", np.ones(len(hashes), dtype=bool))[keep]
    data.update(queries=[data["queries"][i] for i in keep], targets=y[keep],
                speakers=data["speakers"][keep], hashes=hashes[keep],
                logits=logits[keep], q=q[keep], r=r, em=em[keep], er=er)
    data["x"] = np.stack([similarities(a, r, b) for a, b in zip(q[keep], em[keep] @ er.T)])
    return data


def fit(sets, size):
    return fit_ranker([(d["x"][d["paired"]], d["targets"][d["paired"]]) for d in sets], size)


def stats(ranks):
    ranks = np.array(ranks)
    return {"n": len(ranks), **{f"top{k}": float(np.mean(ranks <= k)) for k in [1, 3, 5]},
            "mrr": float(np.mean(1/ranks))}


def measure(scores, labels, true_labels):
    return stats([[labels[i] for i in ranked_labels(row, labels)].index(y)+1
                  for row, y in zip(scores, true_labels)])


def test_gallery(test, train, projected):
    refs, x = test["refs"], test["x"]
    target = test["targets"]
    labels = np.array([r["label"] for r in refs])
    group = np.array([r["group"] for r in refs])
    models = {"contrastive": projected, "active_duration": x[:, :, 0], "birdnet_cosine": x[:, :, -1],
              "alignment": x[:, :, -2], "acoustic": x[:, :, :-1] @ fit(train, len(FEATURES)-1),
              "combined": x @ fit(train, len(FEATURES))}
    report = {"references": len(refs), "labels": len(set(labels))}
    for name, scores in models.items():
        result = {"recording": measure(scores, np.arange(len(refs)), target)}
        if len(set(labels)) > 1:
            result["label"] = measure(scores, labels, labels[target])
        if refs[0]["corpus"] == "birdvox":
            # Exclude every excerpt from the query's original Xeno-canto recording.
            other = np.where(group[None, :] == group[target, None], -np.inf, scores)
            result["other_recording"] = measure(other, labels, labels[target])
        report[name] = result
    return report


def fit_sound(x, y, classes):
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5)
    z = (x-center)/scale
    onehot = (y[:, None] == classes).astype(float)
    weights = z.T @ np.linalg.solve(z @ z.T + z.shape[1]*.3*np.eye(len(z)), onehot)
    return dict(center=center, scale=scale, weights=weights, classes=classes)


def sound_inputs(sets):
    y = np.concatenate([[d["refs"][i]["label"] for i in d["targets"]] for d in sets])
    q = np.vstack([d["q"] for d in sets])
    em = np.vstack([d["em"] for d in sets])
    return np.column_stack((q[:, :9], em)), y


def external_sound(train, test):
    x, y = sound_inputs(train)
    xt, yt = sound_inputs([test])
    classes = np.unique(y)
    known = np.isin(yt, classes)
    out = {"unseen_class": int(sum(~known))}
    for name, cols in [("acoustic", slice(None,9)), ("birdnet", slice(9,None)), ("combined", slice(None))]:
        model = fit_sound(x[:, cols], y, classes)
        scores = ((xt[:, cols]-model["center"])/model["scale"]) @ model["weights"]
        out[name] = measure(scores[known], classes, yt[known])
        for key, mask in [("from_name", ~test["paired"]), ("from_audio", test["paired"])]:
            keep = known & mask
            out[name][key] = measure(scores[keep], classes, yt[keep])
    return out


def sounds(sets):
    y = np.concatenate([[d["refs"][i]["label"] for i in d["targets"]] for d in sets])
    groups = np.concatenate([d["speakers"] for d in sets])
    q = np.vstack([d["q"] for d in sets])
    em = np.vstack([d["em"] for d in sets])
    classes = np.unique(y)
    assert np.all(groups != "")
    out = {"performer_ids": len(np.unique(groups)), "classes": classes.tolist()}
    combined = np.column_stack((q[:, :9], em))
    for name, x in [("acoustic", q[:, :9]), ("birdnet", em), ("combined", combined)]:
        scores = np.zeros((len(y), len(classes)))
        for train, test in GroupKFold(5).split(x, y, groups):
            assert not set(groups[train]) & set(groups[test])
            model = fit_sound(x[train], y[train], classes)
            scores[test] = ((x[test]-model["center"])/model["scale"]) @ model["weights"]
        preds = classes[scores.argmax(1)]
        out[name] = measure(scores, classes, y)
        out[name]["per_class"] = {c: [int(sum(preds[y == c] == c)), int(sum(y == c))] for c in classes}
        out[name]["balanced_accuracy"] = float(np.mean([np.mean(preds[y == c] == c) for c in classes]))
        if name == "combined":
            write_csv("sound_predictions.csv", [dict(participant=g, truth=t, prediction=p)
                                               for g, t, p in zip(groups, y, preds)])
    np.savez_compressed(OUT/"sound_model.npz", **fit_sound(combined, y, classes))
    return out


def write_csv(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gallery(bv, extra, extra_r, extra_em):
    labels = {r["label"] for r in extra}
    missing = sorted({r["label"] for r in bv["refs"]} - labels)
    idx = []
    for name in missing:
        ids = {}
        for i, r in enumerate(bv["refs"]):
            if r["label"] == name:
                ids.setdefault(r["group"], i)
        idx.extend(list(ids.values())[:4])
    return (extra + [bv["refs"][i] for i in idx],
            np.vstack([extra_r, bv["r"][idx]]), np.vstack([extra_em, bv["er"][idx]]))


def evaluate_wide(bv, train, rows, refs, ref_em, projected):
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    targets = [bv["refs"][i] for i in bv["targets"]]
    y = np.array([r["label"] for r in targets])
    features = np.stack([similarities(q, refs, v) for q, v in zip(bv["q"], bv["em"] @ ref_em.T)])
    mask = groups[None, :] != np.array([r["group"] for r in targets])[:, None]
    assert np.all(((labels[None, :] == y[:, None]) & mask).any(1))
    candidates = set(y)
    shortlist = np.isin(labels, list(candidates))
    report = dict(references=len(rows), labels=len(set(labels)),
                  shortlist=dict(labels=len(set(y)), references=int(shortlist.sum())))
    predictions = []
    methods = {"acoustic": features[:, :, :-1] @ fit(train, len(FEATURES)-1),
               "combined": features @ fit(train, len(FEATURES)),
               "contrastive": projected, "birdnet_cosine": features[:, :, -1],
               "alignment": features[:, :, -2], "active_duration": features[:, :, 0]}
    for name, scores in methods.items():
        masked = np.where(mask, scores, -np.inf)
        report[name] = measure(masked, labels, y)
        report["shortlist"][name] = measure(masked[:, shortlist], labels[shortlist], y)
        for i, row in enumerate(masked):
            ranks = [labels[j] for j in ranked_labels(row, labels)]
            restricted = [label for label in ranks if label in candidates]
            predictions.append(dict(method=name, query=bv["queries"][i].name, truth=y[i],
                                    rank=ranks.index(y[i])+1, shortlist_rank=restricted.index(y[i])+1,
                                    matches=" | ".join(ranks[:5])))
    write_csv("species_predictions.csv", predictions)
    return report


def save_index(sets, rows, features, ref_em):
    bv = sets["birdvox"]
    sound_refs = sets["vis"]["refs"] + sets["fg"]["refs"] + sets["sk"]["refs"]
    all_refs = rows + bv["refs"] + sound_refs
    write_csv("gallery.csv", rows)
    weights = fit(list(sets.values()), len(FEATURES))
    np.savez_compressed(OUT/"reference_index.npz", weights=weights,
                        gallery=["species"]*len(rows) + ["songs"]*len(bv["refs"]) + ["sounds"]*len(sound_refs),
                        embeddings=np.vstack([ref_em, bv["er"], sets["vis"]["er"], sets["fg"]["er"], sets["sk"]["er"]]),
                        features=np.vstack([features, bv["r"], sets["vis"]["r"], sets["fg"]["r"], sets["sk"]["r"]]),
                        **{key: [r[key] for r in all_refs] for key in all_refs[0]})


def save_examples(train, sk, bv):
    """Retain the evaluation fits so the app can replay unseen queries."""
    x, y = sound_inputs(train[:2])
    model = fit_sound(x, y, np.unique(y))
    _, labels = sound_inputs([sk])
    known = np.isin(labels, model["classes"])
    bird_targets = [bv["refs"][i] for i in bv["targets"]]
    np.savez_compressed(
        OUT/"public_examples.npz",
        sound_audio=np.array([str(p.relative_to(PROJECT)) for p in sk["queries"]])[known],
        sound_label=labels[known], sound_paired=sk["paired"][known],
        bird_audio=[str(p.relative_to(PROJECT)) for p in bv["queries"]],
        bird_label=[r["label"] for r in bird_targets], bird_group=[r["group"] for r in bird_targets],
        bird_weights=fit(train, len(FEATURES)), sound_weights=fit(train[:2], len(FEATURES)),
        **model)


def main():
    encoder = BirdEncoder()
    sets = {}
    for name in ("vis", "fg", "dev", "eval", "birdvox"):
        print("Encoding", name, flush=True)
        sets[name] = compute(birdvox() if name == "birdvox" else paired(name), encoder)
    sets["sk"] = compute(sketch(), encoder)
    hashes = [h for d in sets.values() for h in d["hashes"]]
    assert len(hashes) == len(set(hashes))
    write_csv("queries.csv", [dict(corpus=name, audio=str(p.relative_to(PROJECT)), pcm16khz_sha256=h,
                                   target=d["refs"][j]["audio"] if prompt else "", label=d["refs"][j]["label"],
                                   participant=g)
                              for name, d in sets.items()
                              for p, h, j, g, prompt in zip(d["queries"], d["hashes"], d["targets"], d["speakers"], d["paired"])])
    report = {"queries": {name: len(d["queries"]) for name, d in sets.items()},
              "pairs": {name: int(d["paired"].sum()) for name, d in sets.items()}}
    train = [sets[k] for k in ("fg", "vis", "dev")]
    sk = sets["sk"]
    report["external_sound"] = external_sound(train[:2], sk)
    train.append(sk)
    bv = sets["birdvox"]
    extra = expanded_refs()
    extra_r, extra_em, _, _ = get_all([PROJECT/r["audio"] for r in extra], encoder)
    rows, features, ref_em = gallery(bv, extra, extra_r, extra_em)
    wide = dict(em=bv["em"], er=ref_em)
    challenge, projection, wide_projection = contrastive(train, [sets["eval"], bv, wide])
    report["challenge_eval"] = test_gallery(sets["eval"], train, challenge)
    report["birdvox"] = test_gallery(bv, train, projection)
    report["overlap"] = original(bv, {
        "acoustic": bv["x"][:, :, :-1] @ fit(train, len(FEATURES)-1),
        "combined": bv["x"] @ fit(train, len(FEATURES)),
        "birdnet_cosine": bv["x"][:, :, -1],
        "contrastive": projection}, measure)
    report["sound_types"] = sounds(train[:2] + [sk])
    names = np.array([s.split("_")[-1] for s in encoder.labels])
    labels = np.array([r["label"] for r in bv["refs"]])
    assert set(labels) <= set(names)
    keep = np.isin(names, labels)
    report["direct_birdnet"] = measure(bv["logits"][:, keep], names[keep], labels[bv["targets"]])
    report["direct_birdnet_global"] = measure(bv["logits"], names, labels[bv["targets"]])
    report["training_weights"] = dict(zip(FEATURES, fit(train, len(FEATURES))))
    report["training_weights_acoustic"] = dict(zip(FEATURES[:-1], fit(train, len(FEATURES)-1)))
    report["wide_search"] = evaluate_wide(bv, train, rows, features, ref_em, wide_projection)
    save_index(sets, rows, features, ref_em)
    save_examples(train, sk, bv)
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    write_csv("references.csv", [r for d in sets.values() for r in d["refs"]] + extra)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
