from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
import mimetypes
from pathlib import Path
import uuid

from supabase import Client, create_client

from mockingbird.settings import SupabaseSettings, get_supabase_settings
from mockingbird.species import load_species, species_lookup


@dataclass(frozen=True)
class SavedContribution:
    submission_id: str
    created_at: str
    mimic_storage_path: str
    reference_storage_path: str | None
    table_name: str
    bucket_name: str


def supabase_store_available() -> bool:
    return get_supabase_settings() is not None


def save_public_contribution(
    audio_bytes: bytes,
    species_common_name: str,
    performer: str = "",
    notes: str = "",
    consent_to_research: bool = True,
    mimic_file_name: str = "mimic.wav",
    mimic_content_type: str | None = None,
    custom_reference_upload: BytesIO | None = None,
    reference_file_name: str | None = None,
    source: str = "streamlit_contribute_app",
) -> SavedContribution:
    settings = _require_supabase_settings()
    client = _get_supabase_client()
    _ensure_bucket_exists(client, settings)

    submission_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    species_info = species_lookup(load_species())[species_common_name]

    mimic_suffix = Path(mimic_file_name or "mimic.wav").suffix or ".wav"
    mimic_storage_path = f"mimics/{_slugify(species_common_name)}/{created_at[:10]}/{submission_id}{mimic_suffix}"
    _upload_bytes(
        client=client,
        settings=settings,
        storage_path=mimic_storage_path,
        payload=audio_bytes,
        file_name=mimic_file_name or f"{submission_id}{mimic_suffix}",
        content_type=mimic_content_type,
    )

    reference_storage_path = None
    if custom_reference_upload is not None:
        uploaded_reference = custom_reference_upload.getvalue()
        if uploaded_reference:
            suffix = Path(reference_file_name or "reference.wav").suffix or ".wav"
            reference_storage_path = (
                f"references/{_slugify(species_common_name)}/{created_at[:10]}/{submission_id}{suffix}"
            )
            _upload_bytes(
                client=client,
                settings=settings,
                storage_path=reference_storage_path,
                payload=uploaded_reference,
                file_name=reference_file_name or f"reference{suffix}",
            )

    row = {
        "id": submission_id,
        "created_at": created_at,
        "species_common_name": species_common_name,
        "species_scientific_name": species_info.scientific_name,
        "performer": performer.strip(),
        "notes": notes.strip(),
        "consent_to_research": bool(consent_to_research),
        "source": source,
        "review_status": "pending",
        "mimic_storage_path": mimic_storage_path,
        "reference_source": "uploaded_reference" if reference_storage_path else "",
        "reference_storage_path": reference_storage_path or "",
        "reference_page_url": "",
        "reference_download_url": "",
        "reference_xc_id": "",
        "reference_recordist": "",
        "reference_type": "",
    }
    client.table(settings.table).insert(row).execute()
    return SavedContribution(
        submission_id=submission_id,
        created_at=created_at,
        mimic_storage_path=mimic_storage_path,
        reference_storage_path=reference_storage_path,
        table_name=settings.table,
        bucket_name=settings.bucket,
    )


def recent_public_contributions(limit: int = 10) -> list[dict]:
    settings = get_supabase_settings()
    if settings is None:
        return []
    client = _get_supabase_client()
    response = (
        client.table(settings.table)
        .select("created_at,species_common_name,performer,notes,review_status")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return list(response.data or [])


def list_submission_species(limit: int = 1000) -> list[str]:
    settings = get_supabase_settings()
    if settings is None:
        return []
    client = _get_supabase_client()
    response = client.table(settings.table).select("species_common_name").limit(limit).execute()
    return [row["species_common_name"] for row in (response.data or []) if row.get("species_common_name")]


def list_public_contributions(
    *,
    limit: int = 1000,
    review_status: str | None = None,
    consent_only: bool = True,
) -> list[dict]:
    settings = _require_supabase_settings()
    client = _get_supabase_client()
    query = client.table(settings.table).select("*").order("created_at", desc=False).limit(limit)
    if review_status:
        query = query.eq("review_status", review_status)
    if consent_only:
        query = query.eq("consent_to_research", True)
    response = query.execute()
    return list(response.data or [])


def download_storage_object(storage_path: str) -> bytes:
    settings = _require_supabase_settings()
    client = _get_supabase_client()
    payload = client.storage.from_(settings.bucket).download(storage_path)
    if isinstance(payload, bytes):
        return payload
    if hasattr(payload, "read"):
        return payload.read()
    if isinstance(payload, memoryview):
        return payload.tobytes()
    return bytes(payload)


def _require_supabase_settings() -> SupabaseSettings:
    settings = get_supabase_settings()
    if settings is None:
        raise RuntimeError("Supabase is not configured. Add Supabase secrets before collecting public submissions.")
    return settings


@lru_cache(maxsize=1)
def _get_supabase_client() -> Client:
    settings = _require_supabase_settings()
    return create_client(settings.url, settings.service_role_key)


def _ensure_bucket_exists(client: Client, settings: SupabaseSettings) -> None:
    try:
        buckets = client.storage.list_buckets()
        if any(getattr(bucket, "name", None) == settings.bucket or getattr(bucket, "id", None) == settings.bucket for bucket in buckets):
            return
    except Exception:
        pass

    try:
        client.storage.create_bucket(
            settings.bucket,
            name=settings.bucket,
            options={
                "public": False,
                "file_size_limit": 10_485_760,
                "allowed_mime_types": [
                    "audio/wav",
                    "audio/x-wav",
                    "audio/mpeg",
                    "audio/mp4",
                    "audio/x-m4a",
                    "audio/ogg",
                    "audio/flac",
                    "audio/x-flac",
                ],
            },
        )
    except Exception:
        # If the bucket already exists or the API shape differs, later uploads will
        # surface the real error with more context.
        return


def _upload_bytes(
    client: Client,
    settings: SupabaseSettings,
    storage_path: str,
    payload: bytes,
    file_name: str,
    content_type: str | None = None,
) -> None:
    guessed_type = content_type or mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    client.storage.from_(settings.bucket).upload(
        path=storage_path,
        file=payload,
        file_options={"content-type": guessed_type, "upsert": "false"},
    )


def _slugify(value: str) -> str:
    return value.lower().replace(" ", "_")
