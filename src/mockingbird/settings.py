from __future__ import annotations

import os
from pathlib import Path
import tomllib

from mockingbird.config import LOCAL_SECRETS_PATH, STREAMLIT_SECRETS_PATH, XC_API_KEY_ENV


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


def _load_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
