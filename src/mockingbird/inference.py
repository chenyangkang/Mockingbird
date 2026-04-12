from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mockingbird.audio import load_audio, trim_and_normalize
from mockingbird.config import MODEL_PATH, SAMPLE_RATE
from mockingbird.modeling import top_k_predictions
from mockingbird.sequence_features import recording_to_representation
from mockingbird.sequence_model import MimicBirdSequenceModel


def load_artifact(path: str | Path = MODEL_PATH) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = MimicBirdSequenceModel(
        n_mels=checkpoint["model_config"]["n_mels"],
        num_classes=len(checkpoint["class_names"]),
        note_feature_dim=checkpoint["model_config"]["note_feature_dim"],
        phrase_feature_dim=checkpoint["model_config"]["phrase_feature_dim"],
        model_dim=checkpoint["model_config"]["model_dim"],
        note_model_dim=checkpoint["model_config"]["note_model_dim"],
        heads=checkpoint["model_config"]["heads"],
        layers=checkpoint["model_config"]["layers"],
        dropout=checkpoint["model_config"]["dropout"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    checkpoint["model"] = model
    return checkpoint


def predict_from_source(source, artifact: dict, top_k: int = 5) -> dict:
    audio, sr = load_audio(source, sample_rate=SAMPLE_RATE)
    return predict_audio(audio, sr=sr, artifact=artifact, top_k=top_k)


def predict_audio(audio: np.ndarray, sr: int, artifact: dict, top_k: int = 5) -> dict:
    cleaned = trim_and_normalize(audio, sr=sr)
    representation = recording_to_representation(cleaned, sr=sr)
    if not representation.phrase_mask.any():
        return {
            "duration_seconds": float(cleaned.size / sr) if cleaned.size else 0.0,
            "phrases_evaluated": 0,
            "predictions": [],
            "top_probability": 0.0,
            "uncertain": True,
        }

    phrase_mels = torch.tensor(representation.phrase_mels[None, ...], dtype=torch.float32)
    note_tokens = torch.tensor(representation.note_tokens[None, ...], dtype=torch.float32)
    note_mask = torch.tensor(representation.note_mask[None, ...], dtype=torch.bool)
    phrase_features = torch.tensor(representation.phrase_features[None, ...], dtype=torch.float32)
    phrase_mask = torch.tensor(representation.phrase_mask[None, ...], dtype=torch.bool)

    with torch.no_grad():
        logits = artifact["model"](phrase_mels, note_tokens, note_mask, phrase_features, phrase_mask)
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    predictions = top_k_predictions(artifact["class_names"], probabilities, k=top_k)

    lookup = {row["common_name"]: row for row in artifact["species"]}
    for item in predictions:
        species = lookup[item["label"]]
        item["mnemonic"] = species["mnemonic"]
        item["habitat_hint"] = species["habitat_hint"]

    return {
        "duration_seconds": float(cleaned.size / sr) if cleaned.size else 0.0,
        "phrases_evaluated": representation.phrase_count,
        "predictions": predictions,
        "top_probability": float(predictions[0]["probability"]) if predictions else 0.0,
        "uncertain": bool(predictions and predictions[0]["probability"] < 0.45),
    }
