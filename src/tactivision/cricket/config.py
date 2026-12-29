"""Cricket data locations. Environment variables override the repo defaults."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cricsheet"
DEFAULT_ARCHIVE = RAW_DIR / "all_json.zip"
ARCHIVE_URL = "https://cricsheet.org/downloads/all_json.zip"
NAMES_URL = "https://cricsheet.org/register/names.csv"
USER_AGENT ="cricket-analytics-portfolio"


def db_path() -> Path:
    override = os.environ.get("TACTIVISION_CRICKET_DB", "").strip()
    return Path(override) if override else PROJECT_ROOT / "data" / "cricket" / "cricket.duckdb"
