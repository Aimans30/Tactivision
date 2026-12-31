"""Analyst settings, read from the environment when used."""

from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MIN_TOKEN_LENGTH = 24


class ConfigError(ValueError):
    """A setting is unusable. The analyst stays off rather than guessing."""


def api_key() -> str | None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "TACTIVISION_LLM_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def access_token() -> str | None:
    """The shared secret callers must present. Too short a value counts as unset."""
    value = os.environ.get("TACTIVISION_ANALYST_TOKEN", "").strip()
    return value if len(value) >= MIN_TOKEN_LENGTH else None


def model() -> str:
    value = os.environ.get("TACTIVISION_LLM_MODEL", "").strip() or DEFAULT_MODEL
    # It becomes part of the request URL.
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,80}", value):
        raise ConfigError("TACTIVISION_LLM_MODEL is not a valid model name")
    return value


def _number(name: str, default: int, lowest: int, highest: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or not lowest <= int(raw) <= highest:
        raise ConfigError(f"{name} must be a whole number from {lowest} to {highest}")
    return int(raw)


def timeout_seconds() -> int:
    return _number("TACTIVISION_LLM_TIMEOUT_SECONDS", 30, 1, 120)


def max_output_tokens() -> int:
    return _number("TACTIVISION_LLM_MAX_OUTPUT_TOKENS", 1024, 64, 8192)


def per_minute() -> int:
    return _number("TACTIVISION_ANALYST_PER_MINUTE", 10, 0, 1000)


def per_day() -> int:
    return _number("TACTIVISION_ANALYST_PER_DAY", 100, 0, 100_000)


def tokens_per_day() -> int:
    return _number("TACTIVISION_ANALYST_TOKENS_PER_DAY", 500_000, 0, 100_000_000)


def usage_db() -> Path:
    override = os.environ.get("TACTIVISION_ANALYST_DB", "").strip()
    return Path(override) if override else PROJECT_ROOT / "data" / "analyst" / "usage.sqlite"
