from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO
import uuid

from mockingbird.config import HUMAN_MIMICS_DIR, HUMAN_MIMICS_METADATA_PATH, RAW_DATA_DIR
from mockingbird.species import load_species, species_lookup


REFERENCE_UPLOADS_DIR = HUMAN_MIMICS_DIR / "reference_uploads"


def available_reference_rows(downloads_csv: Path | None = None) -> list[dict[str, str]]:
    metadata_path = downloads_csv or (RAW_DATA_DIR / "downloads.csv")
    if not metadata_path.exists():
        return []

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if Path(row["local_path"]).exists()]


def save_reference_upload(uploaded_file: BinaryIO, species_common_name: str) -> Path:
    REFERENCE_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(getattr(uploaded_file, "name", "reference.wav")).suffix or ".wav"
    file_name = f'{_timestamp()}_{_slugify(species_common_name)}_reference{suffix}'
    target_path = REFERENCE_UPLOADS_DIR / file_name
    uploaded_file.seek(0)
    target_path.write_bytes(uploaded_file.read())
    return target_path


def save_mimic_example(
    audio_bytes: bytes,
    species_common_name: str,
    performer: str = "",
    notes: str = "",
    reference_row: dict[str, str] | None = None,
    custom_reference_path: Path | None = None,
) -> tuple[Path, Path]:
    HUMAN_MIMICS_DIR.mkdir(parents=True, exist_ok=True)
    species_dir = HUMAN_MIMICS_DIR / _slugify(species_common_name)
    species_dir.mkdir(parents=True, exist_ok=True)

    species_info = species_lookup(load_species())[species_common_name]
    recording_path = species_dir / f"{_timestamp()}_{uuid.uuid4().hex[:8]}.wav"
    recording_path.write_bytes(audio_bytes)

    row = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "species_common_name": species_common_name,
        "species_scientific_name": species_info.scientific_name,
        "performer": performer.strip(),
        "notes": notes.strip(),
        "mimic_path": str(recording_path),
        "reference_source": "uploaded_reference" if custom_reference_path else ("xeno_canto" if reference_row else ""),
        "reference_local_path": str(custom_reference_path) if custom_reference_path else (reference_row or {}).get("local_path", ""),
        "reference_download_url": (reference_row or {}).get("download_url", ""),
        "reference_page_url": (reference_row or {}).get("page_url", ""),
        "reference_xc_id": (reference_row or {}).get("xc_id", ""),
        "reference_recordist": (reference_row or {}).get("recordist", ""),
        "reference_type": (reference_row or {}).get("type", ""),
    }
    _append_metadata_row(HUMAN_MIMICS_METADATA_PATH, row)
    return recording_path, HUMAN_MIMICS_METADATA_PATH


def recent_mimic_rows(limit: int = 10) -> list[dict[str, str]]:
    if not HUMAN_MIMICS_METADATA_PATH.exists():
        return []
    with HUMAN_MIMICS_METADATA_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-limit:][::-1]


def _append_metadata_row(path: Path, row: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _slugify(value: str) -> str:
    return value.lower().replace(" ", "_")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
