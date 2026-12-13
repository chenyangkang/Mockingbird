"""Search ordered, overlapping windows without truncating the original audio."""

import numpy as np

from .retrieval import RATE, describe, resample, unit, ranked_labels
from .transfer import transferable_scores
from .voice import pitched_phrase, timing_features, timing_scores

WINDOW = 3 * RATE
HOP = WINDOW // 2


def starts(length):
    """Include the final sample even when the stride doesn't divide the length."""
    last = max(0, length - WINDOW)
    return np.unique(np.r_[np.arange(0, last, HOP, dtype=int), last])


def frames(x, encoder, whistle=None, ids=()):
    """One ordered sequence per recording. Never join separate sources."""
    rows = []
    for start in starts(len(x)):
        clip = x[start : start + WINDOW]
        try:
            desc, active = describe(clip)
        except ValueError:
            rows.append((start, np.zeros(185), np.zeros(1024), np.zeros(1024), -30.0, False))
            continue
        emb, logits = encoder.encode(active)
        quality = float(np.max(logits[list(ids)])) if ids else 0.0
        tone = np.zeros_like(emb)
        if whistle is not None:
            try:
                _, melody = describe(whistle(clip))
                tone = encoder.encode(melody)[0]
            except ValueError:
                pass
        rows.append((start, desc, emb, tone, quality, True))
    keys = ("starts", "descriptors", "vectors", "tones", "quality", "audible")
    return {
        key: np.asarray(a, dtype=dt)
        for key, a, dt in zip(keys, zip(*rows), (int, "f", "f", "f", "f", bool))
    }


def analyze(audio, sr, encoder):
    wave = resample(audio, sr)
    descriptor, active = describe(wave)
    vector, _ = encoder.encode(active)
    # Trim the exterior only. All internal pauses stay on the timeline.
    local = frames(active, encoder)
    if not local["audible"].any():
        raise ValueError("No audible phrase found.")
    return dict(
        descriptor=descriptor,
        vector=vector,
        starts=local["starts"],
        descriptors=local["descriptors"],
        vectors=local["vectors"],
        audible=local["audible"],
    )


def ordered_paths(scores, owners):
    """Find the best contiguous, forward path for each possible reference endpoint."""
    # Adjacent query steps normally advance by one reference hop. Accommodate
    # slower and faster performances without crossing a recording boundary.
    prev = scores[0].copy()
    first = np.arange(len(prev))
    forward = np.r_[False, owners[1:] == owners[:-1]]
    skip = forward & np.roll(forward, 1)
    for row in scores[1:]:
        one = np.where(forward, np.roll(prev, 1), -np.inf)
        two = np.where(skip, np.roll(prev, 2) - 0.15, -np.inf)
        stay = prev - 0.15
        steps = np.argmax(np.stack([stay, one, two]), axis=0)
        first = first[np.arange(len(first)) - steps]
        prev = np.maximum(np.maximum(stay, one), two) + row
    return prev / len(scores), first


def zscore(x, weights=None):
    mean = np.average(x, axis=-1, weights=weights, keepdims=True)
    sd = np.sqrt(np.average((x - mean) ** 2, axis=-1, weights=weights, keepdims=True))
    return (x - mean) / np.maximum(sd, 1e-6)


def local_scores(query, index, seq, selected, weights):
    if "timing" in query:
        raw = timing_scores(query["timing"], query["reliability"], seq, selected)
        score = zscore(raw, weights)
    else:
        score = acoustic_scores(query, index, seq, selected, weights)
    score -= 0.12 * np.clip(-seq["quality"][selected] - 2, 0, 8)
    score[:, ~seq["audible"][selected]] = -1.0
    score[~query["audible"]] = 0.0
    return score


def acoustic_scores(query, index, seq, selected, weights):
    q, r = query["descriptors"], seq["descriptors"][selected]

    # Compare loudness rhythm and relative changes in the dominant frequency.
    def contours(d):
        a = d[:, 9:73]
        return unit(a - a.mean(1, keepdims=True)), unit(a * d[:, 73:137])

    qa, qp = contours(q)
    ra, rp = contours(r)
    rhythm = 0.55 * (qa @ ra.T) + 0.25 * (qp @ rp.T) + 0.2 * (q[:, -48:] @ r[:, -48:].T)
    natural = unit(query["vectors"] - seq["centroid"]) @ seq["centered"][selected].T
    is_human = query["vector"] @ index["gate"] + index["intercept"] >= 0
    if query.get("style", "whistle" if is_human else "field") == "whistle":
        whistled = unit(query["vectors"] - index["whistle_mean"]) @ seq["whistles"][selected].T
        score = (
            0.65 * zscore(whistled, weights)
            + 0.15 * zscore(natural, weights)
            + 0.2 * zscore(rhythm, weights)
        )
    else:
        score = 0.9 * zscore(natural, weights) + 0.1 * zscore(rhythm, weights)
    return score


def temporal(query, index, seq, keep):
    """Pool all alignments once per source, then map back to the original rows."""
    selected = np.flatnonzero(keep[seq["owner"]])
    owners = seq["owner"][selected]
    by_source, starts_at, counts = np.unique(owners, return_index=True, return_counts=True)
    weights = np.repeat(1.0 / counts, counts)
    scores = local_scores(query, index, seq, selected, weights)
    best, first = ordered_paths(scores, owners)
    # Average exponentiated scores so a longer recording does not get extra votes.
    maximum = np.maximum.reduceat(best, starts_at)
    e = np.exp((best - np.repeat(maximum, counts)) / 0.35)
    pooled = maximum + 0.35 * np.log(np.add.reduceat(e, starts_at) / counts)
    # Store the time range of the single best path for listening.
    end = np.minimum.reduceat(
        np.where(best == np.repeat(maximum, counts), np.arange(len(best)), len(best)), starts_at
    )
    begin_samples = seq["starts"][selected[first[end]]]
    end_samples = np.minimum(seq["samples"][by_source], seq["starts"][selected[end]] + WINDOW)
    ids = np.searchsorted(by_source, seq["recording"][keep])
    return zscore(pooled)[ids], begin_samples[ids], end_samples[ids]


def prepare_search(wave, query, index, encoder, style="auto", melody_query=None):
    """Route using audio only. A singer can override the acoustic gate."""
    if style not in ("auto", "voice", "rhythm", "whistle", "field"):
        raise ValueError("Unrecognized input type.")
    melody, share = None, 0.0
    if style in ("voice", "auto"):
        melody, share = pitched_phrase(wave)
    if style == "auto":
        human = query["vector"] @ index["gate"] + index["intercept"] >= 0
        if share >= 0.30 and (human or share >= 0.65):
            style = "voice"
        elif human and query["descriptor"][7] < -2.25:
            # A noisy attack may carry timing without a stable pitched component.
            style = "rhythm"
        else:
            style = "whistle" if human else "field"
    if style in ("field", "whistle"):
        return dict(query, style=style)
    _, active = describe(wave)
    timing, reliability = timing_features(active, query["starts"], WINDOW)
    if melody is None or share < 0.18:
        style = "rhythm"
    if style == "voice" and melody_query is None:
        try:
            melody_query = analyze(melody, RATE, encoder)
        except ValueError:
            style = "rhythm"
    if style == "rhythm" or not melody_query:
        style, melody_query = "rhythm", None
        reliability[:] = 0.0
    else:
        melody_query = dict(melody_query, style="whistle")
    return dict(
        query, style=style, timing=timing, reliability=reliability, melody=melody_query, share=share
    )


def species_support(scores, labels, groups):
    """Balance the best match with support from other recordings of that species."""
    _, first = np.unique(groups, return_index=True)
    _, ids = np.unique(labels, return_inverse=True)
    means = np.bincount(ids[first], scores[first]) / np.bincount(ids[first])
    return 0.5 * (scores + means[ids])


def calibrate_voice(scores, seq, keep, channel):
    # Suppress references that match unrelated imitations very often.
    mean = seq["background_mean"][channel, keep]
    sd = seq["background_sd"][channel, keep]
    return (scores - mean) / np.sqrt(np.maximum(0.35, sd))


def score_search(query, index, seq, keep):
    if not keep.any():
        raise ValueError("No other recordings are available for those species.")
    style = query["style"]
    if style in ("voice", "rhythm"):
        # The separate pitch path also uses the singer's relative pitch.
        timing = dict(query, reliability=0.20 * query["reliability"])
        pulse, lo, hi = temporal(timing, index, seq, keep)
        # The short-clip and full-recording collections have different score spreads.
        # Subtracting their background offsets together hurt mixed-library searches.
        homogeneous = len(np.unique(index["corpus"][keep])) == 1
        if homogeneous:
            pulse = calibrate_voice(pulse, seq, keep, 1 if style == "rhythm" else 0)
        pulse = species_support(pulse, index["label"][keep], index["group"][keep])
        if style == "rhythm":
            return pulse, lo, hi
        tune, _, _ = temporal(query["melody"], index, seq, keep)
        if homogeneous:
            tune = zscore(calibrate_voice(tune, seq, keep, 2))
        weight = 0.30 * min(1.0, query["share"] / 0.6)
        return (1 - weight) * zscore(pulse) + weight * tune, lo, hi

    local, lo, hi = temporal(query, index, seq, keep)
    natural = transferable_scores(query["descriptor"], query["vector"], index)[keep]
    whole = zscore(natural)
    if style == "whistle":
        tonal = index["whistles"][keep] @ unit(query["vector"] - index["whistle_mean"])
        whole = zscore(0.25 * whole + 0.75 * zscore(tonal))
    return 0.25 * whole + 0.75 * local, lo, hi


def search_sequence(
    audio, sr, index, seq, encoder, candidates=None, exclude=None, limit=5, style="auto"
):
    wave = resample(audio, sr)
    query = prepare_search(wave, analyze(wave, RATE, encoder), index, encoder, style)
    keep = np.ones(len(index["label"]), bool)
    if candidates is not None:
        keep &= np.isin(index["label"], list(candidates))
    if exclude is not None:
        keep &= index["group"] != exclude
    scores, lo, hi = score_search(query, index, seq, keep)
    result = []
    fields = ("label", "zh", "cue", "source", "author", "license", "audio", "group")
    refs = np.flatnonzero(keep)
    for j in ranked_labels(scores, index["label"][keep]):
        i = refs[j]
        row = {k: str(index[k][i]) for k in fields}
        row.update(
            style=query["style"],
            audio=str(seq["source"][i]),
            start=lo[j] / RATE,
            end=hi[j] / RATE,
            seconds=seq["samples"][i] / RATE,
        )
        result.append(row)
        if len(result) == limit:
            break
    return result


def load_sequence(folder, transfer_path, calibrated=True):
    """Require the same row order for sound, window and timing features."""
    import hashlib

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    path = folder / "sequences.npz"
    with np.load(path) as windows, np.load(folder / "voice.npz") as timing:
        if windows["fingerprint"] != digest(transfer_path) or timing["fingerprint"] != digest(path):
            raise ValueError("Rebuild the sliding search and voice index for this library.")
        seq = {**windows, **timing}
    if calibrated:
        with np.load(folder / "background.npz") as bg:
            if bg["fingerprint"] != digest(folder / "voice.npz"):
                raise ValueError("Recalibrate voice search for this library.")
            sample = np.concatenate([bg["proxy"], bg["public"]])
            seq["background_mean"] = np.nanmean(sample, axis=0)
            seq["background_sd"] = np.nanstd(sample, axis=0)
    return seq
