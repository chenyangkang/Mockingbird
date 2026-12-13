"""Use one similarity function for every bird, including new reference species."""
import numpy as np

from .retrieval import describe, resample, similarities, unit, ranked_labels


def centered_scores(acoustic, embedding, index):
    shifted = unit(embedding - index["human_mean"])
    cosine = index["centered"] @ shifted
    return similarities(acoustic, index["features"], cosine) @ index["weights"]


def transferable_scores(acoustic, embedding, index):
    # A generic match for many unrelated imitations carries less evidence.
    return centered_scores(acoustic, embedding, index) - index["offset"]


COMMON = ("白头鹎", "珠颈斑鸠", "喜鹊", "灰喜鹊", "八哥", "画眉", "鹊鸲", "乌鸫", "树麻雀", "大山雀")


def imitation_scores(acoustic, embedding, index, keep, weight=.75):
    # Standardize on eligible candidates only, after removing the original prompt.
    natural = transferable_scores(acoustic, embedding, index)[keep]
    # Keep natural bird timbre when the recording resembles a field example.
    if "gate" in index and embedding @ index["gate"] + index["intercept"] < 0:
        return natural
    tonal = index["whistles"][keep] @ unit(embedding-index["whistle_mean"])

    def standardized(values):
        return (values-values.mean()) / max(values.std(), 1e-6)

    return (1-weight)*standardized(natural) + weight*standardized(tonal)


def matches(audio, rate, index, encoder, candidates=None, exclude=None, limit=5):
    descriptor, active = describe(resample(audio, rate))
    vector, _ = encoder.encode(active)
    keep = np.ones(len(index["label"]), dtype=bool)
    if candidates is not None:
        keep &= np.isin(index["label"], list(candidates))
    if exclude is not None:
        keep &= index["group"] != exclude
    ids = np.flatnonzero(keep)
    if not len(ids):
        raise ValueError("No other recordings are available for those species.")
    fields = ("label", "zh", "cue", "source", "author", "license", "audio", "group")
    scores = imitation_scores(descriptor, vector, index, keep)
    ranks = list(ranked_labels(scores, index["label"][ids]))
    return [{key: str(index[key][ids[i]]) for key in fields} for i in ranks[:limit]]
