from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mockingbird.audio import load_audio
from mockingbird.config import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    HUMAN_MIMICS_METADATA_PATH,
    LEARNING_RATE,
    METRICS_PATH,
    MIMIC_SAMPLE_WEIGHT,
    MODEL_DIM,
    MODEL_PATH,
    N_MELS,
    NOTE_FEATURE_DIM,
    NOTE_MODEL_DIM,
    PHRASE_FEATURE_DIM,
    RAW_DATA_DIR,
    SAMPLE_RATE,
    SEED,
    SUPABASE_IMPORTS_METADATA_PATH,
    TRAIN_EPOCHS,
    TRANSFORMER_HEADS,
    TRANSFORMER_LAYERS,
    WEIGHT_DECAY,
)
from mockingbird.sequence_features import make_recording_examples
from mockingbird.sequence_model import MimicBirdSequenceModel
from mockingbird.species import load_species


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Mockingbird hierarchical sequence model.")
    parser.add_argument("--metadata", type=Path, default=RAW_DATA_DIR / "downloads.csv")
    parser.add_argument(
        "--mimic-metadata",
        type=Path,
        nargs="*",
        default=[HUMAN_MIMICS_METADATA_PATH, SUPABASE_IMPORTS_METADATA_PATH],
        help="One or more mimic metadata CSVs. By default, local and synced Supabase imports are both included.",
    )
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=METRICS_PATH)
    parser.add_argument("--augmentations", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


class RecordingDataset(Dataset):
    def __init__(self, examples: list[dict], class_to_index: dict[str, int]) -> None:
        self.examples = examples
        self.class_to_index = class_to_index

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        row = self.examples[index]
        return {
            "phrase_mels": torch.tensor(row["phrase_mels"], dtype=torch.float32),
            "note_tokens": torch.tensor(row["note_tokens"], dtype=torch.float32),
            "note_mask": torch.tensor(row["note_mask"], dtype=torch.bool),
            "phrase_features": torch.tensor(row["phrase_features"], dtype=torch.float32),
            "phrase_mask": torch.tensor(row["phrase_mask"], dtype=torch.bool),
            "label": torch.tensor(self.class_to_index[row["label"]], dtype=torch.long),
            "source": row["source"],
        }


def load_download_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [{**row, "source": "bird_reference"} for row in rows if Path(row["local_path"]).exists()]


def load_mimic_rows(paths: list[Path]) -> list[dict[str, str]]:
    combined_rows: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
        for row in raw_rows:
            local_path = row.get("mimic_path", "")
            common_name = row.get("species_common_name", "")
            if not local_path or not common_name or not Path(local_path).exists():
                continue
            dedupe_key = (common_name, local_path)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            combined_rows.append(
                {
                    "common_name": common_name,
                    "local_path": local_path,
                    "source": row.get("source", "human_mimic") or "human_mimic",
                }
            )
    return combined_rows


def split_recordings(rows: list[dict[str, str]], seed: int = SEED) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rng = np.random.default_rng(seed)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["common_name"]].append(row)

    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    for class_rows in grouped.values():
        shuffled = class_rows[:]
        rng.shuffle(shuffled)
        if len(shuffled) <= 1:
            train_rows.extend(shuffled)
            continue
        holdout_count = max(1, int(round(len(shuffled) * 0.2)))
        val_rows.extend(shuffled[:holdout_count])
        train_rows.extend(shuffled[holdout_count:])
    return train_rows, val_rows


def rows_to_recording_examples(
    rows: list[dict[str, str]],
    augmentations: int,
    seed: int,
) -> list[dict]:
    examples: list[dict] = []
    total_rows = len(rows)
    for row_index, row in enumerate(rows):
        audio, sr = load_audio(row["local_path"], sample_rate=SAMPLE_RATE)
        examples.extend(
            make_recording_examples(
                audio=audio,
                label=row["common_name"],
                source=row["source"],
                sr=sr,
                augmentations=augmentations,
                seed=seed + row_index,
            )
        )
        if (row_index + 1) % 25 == 0 or row_index + 1 == total_rows:
            print(f"Prepared {row_index + 1}/{total_rows} recordings...", flush=True)
    return examples


def compute_topk(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    if logits.numel() == 0:
        return 0.0
    topk = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
    hits = topk.eq(labels.unsqueeze(1)).any(dim=1).float()
    return float(hits.mean().item())


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    total = 0
    total_loss = 0.0
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            phrase_mels = batch["phrase_mels"].to(device)
            note_tokens = batch["note_tokens"].to(device)
            note_mask = batch["note_mask"].to(device)
            phrase_features = batch["phrase_features"].to(device)
            phrase_mask = batch["phrase_mask"].to(device)
            labels = batch["label"].to(device)
            logits = model(phrase_mels, note_tokens, note_mask, phrase_features, phrase_mask)
            loss = criterion(logits, labels)
            batch_size = labels.size(0)
            total += batch_size
            total_loss += float(loss.item()) * batch_size
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    if not all_labels:
        return {
            "loss": None,
            "top1": None,
            "top3": None,
            "top5": None,
            "count": 0,
        }

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    return {
        "loss": total_loss / max(total, 1),
        "top1": compute_topk(logits, labels, 1),
        "top3": compute_topk(logits, labels, 3),
        "top5": compute_topk(logits, labels, 5),
        "count": int(labels.size(0)),
    }


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def average_phrase_count(examples: list[dict]) -> float:
    if not examples:
        return 0.0
    return float(np.mean([row["phrase_count"] for row in examples]))


def main() -> None:
    args = parse_args()
    bird_rows = load_download_rows(args.metadata)
    mimic_rows = load_mimic_rows(args.mimic_metadata)
    if not bird_rows and not mimic_rows:
        raise FileNotFoundError("No training metadata was found. Provide bird downloads, human mimic examples, or both.")

    mimic_train_rows, mimic_val_rows = split_recordings(mimic_rows, seed=SEED)
    train_rows = bird_rows + mimic_train_rows
    if len({row["common_name"] for row in train_rows}) < 2:
        raise RuntimeError("Training needs at least two species across bird data and human mimic training rows.")

    print(
        f"Loaded {len(bird_rows)} bird-reference recordings, "
        f"{len(mimic_train_rows)} mimic-train recordings, and {len(mimic_val_rows)} held-out mimic recordings.",
        flush=True,
    )
    print("Building recording-level sequence examples...", flush=True)
    train_examples = rows_to_recording_examples(train_rows, augmentations=args.augmentations, seed=SEED)
    val_examples = rows_to_recording_examples(mimic_val_rows, augmentations=0, seed=SEED + 1000)
    if not train_examples:
        raise RuntimeError("No training recording examples were produced.")

    class_names = sorted({row["label"] for row in train_examples})
    class_to_index = {label: index for index, label in enumerate(class_names)}

    train_dataset = RecordingDataset(train_examples, class_to_index)
    val_dataset = RecordingDataset(val_examples, class_to_index)

    class_counts = Counter(example["label"] for example in train_examples)
    sample_weights = []
    for example in train_examples:
        class_weight = 1.0 / class_counts[example["label"]]
        source_boost = MIMIC_SAMPLE_WEIGHT if example["source"] == "human_mimic" else 1.0
        sample_weights.append(class_weight * source_boost)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    device = choose_device()
    model = MimicBirdSequenceModel(
        n_mels=N_MELS,
        num_classes=len(class_names),
        note_feature_dim=NOTE_FEATURE_DIM,
        phrase_feature_dim=PHRASE_FEATURE_DIM,
        model_dim=MODEL_DIM,
        note_model_dim=NOTE_MODEL_DIM,
        heads=TRANSFORMER_HEADS,
        layers=TRANSFORMER_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    label_indices = torch.tensor([class_to_index[example["label"]] for example in train_examples], dtype=torch.long)
    train_class_counts = Counter(label_indices.tolist())
    class_weight_values = torch.tensor(
        [1.0 / train_class_counts.get(index, 1) for index in range(len(class_names))],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weight_values)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_state = None
    best_score = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []

    print(f"Training on {device} for up to {args.epochs} epochs...", flush=True)
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            phrase_mels = batch["phrase_mels"].to(device)
            note_tokens = batch["note_tokens"].to(device)
            note_mask = batch["note_mask"].to(device)
            phrase_features = batch["phrase_features"].to(device)
            phrase_mask = batch["phrase_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(phrase_mels, note_tokens, note_mask, phrase_features, phrase_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            seen += batch_size

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "human_mimic_val_top1": val_metrics["top1"],
                "human_mimic_val_top3": val_metrics["top3"],
                "human_mimic_val_top5": val_metrics["top5"],
            }
        )

        top1_text = "N/A" if val_metrics["top1"] is None else f"{val_metrics['top1']:.3f}"
        top3_text = "N/A" if val_metrics["top3"] is None else f"{val_metrics['top3']:.3f}"
        print(
            f"Epoch {epoch + 1}/{args.epochs}: train_loss={train_loss:.4f}, "
            f"mimic_val_top1={top1_text}, mimic_val_top3={top3_text}",
            flush=True,
        )

        score = val_metrics["top3"] if val_metrics["top3"] is not None else -train_loss
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if val_metrics["count"] > 0 and epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("Stopping early because held-out human-mimic validation stopped improving.", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val_metrics = evaluate(model, val_loader, device)
    species_rows = [row.to_dict() for row in load_species()]
    train_source_counts = Counter(example["source"] for example in train_examples)
    train_label_counts = Counter(example["label"] for example in train_examples)
    val_label_counts = Counter(example["label"] for example in val_examples)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "validation_domain": "human_mimics_only",
        "n_train_bird_recordings": len(bird_rows),
        "n_train_mimic_recordings": len(mimic_train_rows),
        "n_val_mimic_recordings": len(mimic_val_rows),
        "n_train_recording_examples": len(train_examples),
        "n_val_recording_examples": len(val_examples),
        "avg_train_phrases_per_recording": average_phrase_count(train_examples),
        "avg_val_phrases_per_recording": average_phrase_count(val_examples),
        "train_source_counts": dict(train_source_counts),
        "train_recording_counts": dict(train_label_counts),
        "val_recording_counts": dict(val_label_counts),
        "human_mimic_val_top1_accuracy": final_val_metrics["top1"],
        "human_mimic_val_top3_accuracy": final_val_metrics["top3"],
        "human_mimic_val_top5_accuracy": final_val_metrics["top5"],
        "human_mimic_val_loss": final_val_metrics["loss"],
        "epochs_trained": len(history),
        "history": history,
        "notes": (
            "Hierarchical PyTorch model trained on bird references plus human mimic train split; "
            "validated only on held-out human mimic recordings."
        ),
    }

    checkpoint = {
        "artifact_type": "pytorch_hierarchical_sequence_classifier",
        "class_names": class_names,
        "species": species_rows,
        "metrics": metrics,
        "model_state": {key: value.cpu() for key, value in model.state_dict().items()},
        "model_config": {
            "n_mels": N_MELS,
            "note_feature_dim": NOTE_FEATURE_DIM,
            "phrase_feature_dim": PHRASE_FEATURE_DIM,
            "model_dim": MODEL_DIM,
            "note_model_dim": NOTE_MODEL_DIM,
            "heads": TRANSFORMER_HEADS,
            "layers": TRANSFORMER_LAYERS,
            "dropout": DROPOUT,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model to {args.output}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
