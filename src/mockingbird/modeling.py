from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def top_k_predictions(
    class_names: Sequence[str],
    probabilities: np.ndarray,
    k: int = 5,
) -> list[dict[str, float | str]]:
    order = np.argsort(probabilities)[::-1][:k]
    return [
        {
            "label": str(class_names[index]),
            "probability": float(probabilities[index]),
        }
        for index in order
    ]


def top_k_accuracy(probabilities: np.ndarray, labels: Sequence[str], class_names: Sequence[str], k: int) -> float:
    label_to_index = {label: idx for idx, label in enumerate(class_names)}
    target_indices = np.array([label_to_index[label] for label in labels], dtype=np.int64)
    top_indices = np.argsort(probabilities, axis=1)[:, ::-1][:, :k]
    hits = [target in guesses for target, guesses in zip(target_indices, top_indices, strict=True)]
    return float(np.mean(hits)) if hits else 0.0
