"""Select physical features for cross-recording matches relative to unrelated imitations."""

import json
from itertools import combinations
import numpy as np
from scipy import ndimage
from library import OLD, OUT, ROOT, rows, read_audio, write
from prepare_transfer import V2
from select_features import measure, sounds
from mockingbird.retrieval import RATE
from mockingbird.voice import bird_track
from mockingbird.sound_rules import SCALES, stack, traits, votes

V3 = OUT.parent / "v3"


def surrogate(x, i):
    """A separate, deliberately imperfect simulator for development species only."""
    hz, energy, valid = bird_track(x)
    pitch = np.log2(hz)
    pitch = ndimage.gaussian_filter1d(pitch - np.median(pitch[valid]), 3)
    rng = np.random.default_rng(1729 + i)
    time = np.linspace(0, len(hz) - 1, int(len(x) * rng.uniform(0.9, 1.5)))
    t = np.arange(len(hz))
    register = rng.uniform(145, 270) if i % 2 == 0 else rng.uniform(950, 1750)
    contour = register * 2 ** np.clip(pitch * rng.uniform(0.4, 1.0), -1, 1)
    phase = 2 * np.pi * np.cumsum(np.interp(time, t, contour)) / RATE
    amp = np.interp(time, t, ndimage.gaussian_filter1d(energy, 2))
    wave = np.sin(phase)
    if i % 2 == 0:
        wave += 0.4 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
    return (amp * wave / max(amp.max(), 1.0e-8)).astype("f")


def background():
    # Choose unrelated species before scoring, independently of the test ranks.
    tasks = rows(OLD / "queries.csv")
    protected = {r["label"] for r in tasks if r["corpus"] == "birdvox"}
    items = rows(OUT / "sources.csv")
    candidates = [
        i for i, r in enumerate(items) if r["corpus"] == "multi" and r["label"] not in protected
    ]
    species = sorted(set(items[i]["label"] for i in candidates))
    controls = set(species[::5])
    cache = V3 / "imitations.npz"
    if not cache.exists():
        generated = [
            traits(surrogate(read_audio(ROOT / items[i]["audio"]), i), True) for i in candidates
        ]
        np.savez_compressed(cache, **stack(generated))
    with np.load(cache) as data:
        z = dict(data)
        generated = [{k: v[j] for k, v in z.items()} for j in range(len(candidates))]
    null = [traits(read_audio(ROOT / r["audio"]), True) for r in tasks if r["corpus"] == "dev"]
    tests = []
    for i, q in zip(candidates, generated):
        if items[i]["label"] in controls:
            null.append(q)
        else:
            tests.append((i, q))
    return null, tests, sorted(controls)


def baseline(controls, bank, keys):
    return np.mean([votes(q, bank, keys) for q in controls], axis=0)


def run():
    V3.mkdir(exist_ok=True, parents=True)
    controls, examples, reserved = background()
    programs = [p for n in range(1, 5) for p in combinations(SCALES, n)]
    results = {}
    summary = {}
    objective = np.zeros(len(programs))
    items = rows(OUT / "sources.csv")
    with np.load(V2 / "traits.npz") as data:
        bird = dict(data)
    bias = baseline(controls, bird, SCALES)
    use = np.array([i for i, q in examples])
    labs = np.array([items[i]["label"] for i in use])
    groups = np.array([items[i]["group"] for i in use])
    cases = []
    for i, q in examples:
        keep = groups != items[i]["group"]
        label = items[i]["label"]
        if (keep & (labs == label)).any():
            cases.append(((votes(q, bird, SCALES) - bias)[use], keep, label))
    results["bird"] = measure(cases, labs, programs)
    summary["bird"] = dict(n=len(cases), classes=len(set(labs)), targets=len({r[2] for r in cases}))
    print(summary, flush=True)
    refs = sounds()
    source = np.array([r["group"] for r in refs])
    labels = np.array([r["label"] for r in refs])
    ids = {r["audio"]: r["group"] for r in refs}
    bank = stack([traits(read_audio(ROOT / r["audio"]), False) for r in refs])
    offsets = baseline(controls, bank, SCALES)
    cases = []
    for r in rows(OLD / "queries.csv"):
        if r["target"] not in ids:
            continue
        keep = source != ids[r["target"]]
        if (keep & (labels == r["label"])).any():
            x = traits(read_audio(ROOT / r["audio"]), True)
            cases.append((votes(x, bank, SCALES) - offsets, keep, r["label"]))
    results["human"] = measure(cases, labels, programs)
    summary["human"] = dict(n=len(cases), classes=len(set(labels)), targets=len({r[2] for r in cases}))
    for metric, chance in results.values():
        objective += 0.5 * (metric - chance) / (1 - chance)
    winner = min(
        np.flatnonzero(objective >= objective.max() - 0.002),
        key=lambda i: (len(programs[i]), -objective[i], i),
    )
    info = dict(
        features=programs[winner],
        objective=objective[winner],
        tasks=summary,
        controls=len(controls),
        reserved_species=reserved,
        tested=len(programs),
    )
    write(
        V3 / "search.csv",
        [
            dict(
                features=" ".join(programs[i]),
                objective=objective[i],
                human=results["human"][0][i],
                bird=results["bird"][0][i],
            )
            for i in np.argsort(-objective)
        ],
    )
    (V3 / "selected.json").write_text(json.dumps(info, indent=2) + "\n")
    np.savez_compressed(V3 / "controls.npz", **stack(controls))
    print(info["features"], info["tasks"], len(controls))


if __name__ == "__main__":
    run()
