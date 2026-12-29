"""Run the four acoustic comparisons and optionally add timbre votes."""

from pathlib import Path

import numpy as np

from . import timbre
from .sound_rules import traits, votes, order

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data/05_program_search/v3/recognizer.npz"
KEYS = ("duty", "regularity", "pulse", "direction")
NAMES = ("发声与停顿", "节奏规律性", "重复速度", "音高走向")


def load_index(path=INDEX):
    with np.load(path, allow_pickle=False) as z:
        if tuple(z["keys"]) != KEYS:
            raise ValueError("请重新生成参考库。")
        return dict(z)


def match(wave, bank, candidates=None, exclude=None):
    """Rank whole phrases. The scores express similarity relative to other queries."""
    q = traits(wave, imitation=True)
    adjusted = votes(q, bank, KEYS) - bank["bias"]
    names = NAMES
    if "timbre" in bank:
        extra = timbre.compare(timbre.profile(wave), bank)
        adjusted = np.column_stack([adjusted, extra])
        names = NAMES + timbre.NAMES
    allowed = np.ones(len(bank["label"]), bool)
    if candidates is not None:
        allowed &= np.isin(bank["label"], list(candidates))
    if exclude is not None:
        allowed &= bank["group"] != exclude
    ids = order(adjusted.mean(1), bank["label"], allowed)
    for i in ids:
        row = {
            k: str(bank[k][i]) for k in ("label", "zh", "audio", "author", "source", "license", "group")
        }
        row["contributions"] = dict(zip(names, adjusted[i].tolist()))
        yield row
