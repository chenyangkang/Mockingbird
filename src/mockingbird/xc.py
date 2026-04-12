from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import csv
import time

import requests

from mockingbird.config import (
    ALLOWED_LICENSE_SNIPPETS,
    NONCOMMERCIAL_LICENSE_SNIPPETS,
    RAW_DATA_DIR,
    XC_API_KEY_ENV,
    XC_API_URL,
)
from mockingbird.settings import get_xeno_canto_api_key
from mockingbird.species import Species


@dataclass(frozen=True)
class Recording:
    xc_id: str
    common_name: str
    scientific_name: str
    recordist: str
    quality: str
    license_url: str
    type: str
    download_url: str
    page_url: str
    length: str
    file_name: str


def fetch_recordings_for_species(
    species: Species,
    per_species: int,
    session: requests.Session | None = None,
    sleep_seconds: float = 0.4,
    api_key: str | None = None,
    allow_noncommercial: bool = False,
) -> list[Recording]:
    session = session or requests.Session()
    api_key = get_xeno_canto_api_key(api_key)
    if not api_key:
        raise RuntimeError(
            f"Missing {XC_API_KEY_ENV}. Set the env var or run `python -m mockingbird.cli set-xc-key YOUR_KEY`."
        )

    results: list[Recording] = []
    seen_ids: set[str] = set()
    allowed_license_snippets = ALLOWED_LICENSE_SNIPPETS + (
        NONCOMMERCIAL_LICENSE_SNIPPETS if allow_noncommercial else ()
    )

    for quality in ("A", "B"):
        page = 1
        while len(results) < per_species:
            params = {
                "query": f'sp:"{species.scientific_name}" q:{quality} len_lt:45',
                "page": page,
                "key": api_key,
            }
            response = session.get(XC_API_URL, params=params, timeout=60)
            response.raise_for_status()
            payload = response.json()
            recordings = payload.get("recordings", [])
            if not recordings:
                break

            for item in recordings:
                xc_id = str(item.get("id"))
                if xc_id in seen_ids:
                    continue

                license_url = item.get("lic", "")
                if not any(snippet in license_url for snippet in allowed_license_snippets):
                    continue

                audio_url = item.get("file", "")
                if audio_url.startswith("//"):
                    audio_url = f"https:{audio_url}"
                elif audio_url.startswith("/"):
                    audio_url = f"https://xeno-canto.org{audio_url}"

                recording = Recording(
                    xc_id=xc_id,
                    common_name=species.common_name,
                    scientific_name=species.scientific_name,
                    recordist=item.get("rec", "").strip(),
                    quality=item.get("q", "").strip(),
                    license_url=license_url,
                    type=item.get("type", "").strip(),
                    download_url=audio_url,
                    page_url=f'https://xeno-canto.org/{item.get("id")}',
                    length=item.get("length", "").strip(),
                    file_name=item.get("file-name", "").strip() or f'{item.get("id")}.mp3',
                )
                results.append(recording)
                seen_ids.add(xc_id)
                if len(results) >= per_species:
                    break

            page += 1
            time.sleep(sleep_seconds)
            if page > int(payload.get("numPages", 1)):
                break

    return results


def download_recording(
    recording: Recording,
    species_dir: Path | None = None,
    session: requests.Session | None = None,
) -> Path:
    session = session or requests.Session()
    species_dir = species_dir or RAW_DATA_DIR / recording.common_name.replace(" ", "_").lower()
    species_dir.mkdir(parents=True, exist_ok=True)
    target_path = species_dir / recording.file_name

    if target_path.exists():
        return target_path

    response = session.get(recording.download_url, timeout=120)
    response.raise_for_status()
    target_path.write_bytes(response.content)
    return target_path


def write_metadata(rows: list[dict[str, Any]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
