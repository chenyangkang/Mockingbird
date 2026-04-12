from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib

from mockingbird.config import (
    DEFAULT_SUPABASE_BUCKET,
    DEFAULT_SUPABASE_TABLE,
    LOCAL_SECRETS_PATH,
    STREAMLIT_SECRETS_PATH,
    SUPABASE_BUCKET_ENV,
    SUPABASE_SERVICE_ROLE_KEY_ENV,
    SUPABASE_TABLE_ENV,
    SUPABASE_URL_ENV,
    XC_API_KEY_ENV,
)


@dataclass(frozen=True)
class SupabaseSettings:
    url: str
    service_role_key: str
    bucket: str = DEFAULT_SUPABASE_BUCKET
    table: str = DEFAULT_SUPABASE_TABLE


def get_xeno_canto_api_key(explicit_value: str | None = None) -> str | None:
    if explicit_value:
        return explicit_value

    env_value = os.environ.get(XC_API_KEY_ENV)
    if env_value:
        return env_value

    for path in (LOCAL_SECRETS_PATH, STREAMLIT_SECRETS_PATH):
        config = _load_toml(path)
        if not config:
            continue

        direct_value = config.get("xeno_canto_api_key")
        if isinstance(direct_value, str) and direct_value.strip():
            return direct_value.strip()

        section = config.get("secrets", {})
        if isinstance(section, dict):
            section_value = section.get("xeno_canto_api_key")
            if isinstance(section_value, str) and section_value.strip():
                return section_value.strip()

    return None


def save_xeno_canto_api_key(value: str, destination: Path = LOCAL_SECRETS_PATH) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# Local secrets for Mockingbird.\n"
        "# This file is gitignored.\n"
        f'xeno_canto_api_key = "{value.strip()}"\n'
    )
    destination.write_text(content, encoding="utf-8")
    return destination


def get_supabase_settings() -> SupabaseSettings | None:
    url = _get_secret_value("supabase_url", SUPABASE_URL_ENV)
    service_role_key = _get_secret_value("supabase_service_role_key", SUPABASE_SERVICE_ROLE_KEY_ENV)
    if not url or not service_role_key:
        return None

    bucket = _get_secret_value("supabase_bucket", SUPABASE_BUCKET_ENV) or DEFAULT_SUPABASE_BUCKET
    table = _get_secret_value("supabase_table", SUPABASE_TABLE_ENV) or DEFAULT_SUPABASE_TABLE
    return SupabaseSettings(
        url=url,
        service_role_key=service_role_key,
        bucket=bucket,
        table=table,
    )


def supabase_is_configured() -> bool:
    return get_supabase_settings() is not None


def get_streamlit_secret_example() -> str:
    return (
        '[supabase]\n'
        'supabase_url = "https://YOUR_PROJECT.supabase.co"\n'
        'supabase_service_role_key = "YOUR_SERVICE_ROLE_KEY"\n'
        f'supabase_bucket = "{DEFAULT_SUPABASE_BUCKET}"\n'
        f'supabase_table = "{DEFAULT_SUPABASE_TABLE}"\n'
    )


def _get_secret_value(key: str, env_name: str) -> str | None:
    env_value = os.environ.get(env_name)
    if env_value and env_value.strip():
        return env_value.strip()

    for path in (LOCAL_SECRETS_PATH, STREAMLIT_SECRETS_PATH):
        config = _load_toml(path)
        if not config:
            continue

        direct_value = config.get(key)
        if isinstance(direct_value, str) and direct_value.strip():
            return direct_value.strip()

        section = config.get("supabase", {})
        if isinstance(section, dict):
            section_value = section.get(key)
            if isinstance(section_value, str) and section_value.strip():
                return section_value.strip()

        secrets = config.get("secrets", {})
        if isinstance(secrets, dict):
            nested_value = secrets.get(key)
            if isinstance(nested_value, str) and nested_value.strip():
                return nested_value.strip()

    return None


def _load_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
