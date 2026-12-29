"""Locations and limits. Environment variables are read when used, not at import."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ALLOWED_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv", ".avi")
MAX_SECONDS = 120
MAX_FPS = 240
MAX_PIXELS = 3840 * 2160
MAX_PENDING_JOBS = 20

# A running job whose worker has not reported for this long is treated as interrupted.
LEASE_SECONDS = 60
HEARTBEAT_SECONDS = 5
MAX_INTERRUPTIONS = 2


def data_dir() -> Path:
    return Path(os.environ.get("TACTIVISION_VIDEO_DIR") or PROJECT_ROOT / "data" / "video")


def models_dir() -> Path:
    return Path(os.environ.get("TACTIVISION_VIDEO_MODELS") or PROJECT_ROOT / "models" / "video")


def max_upload_bytes() -> int:
    return int(os.environ.get("TACTIVISION_MAX_UPLOAD_MB", "200")) * 1024 * 1024


def uploads_enabled() -> bool:
    value = os.environ.get("TACTIVISION_UPLOADS_ENABLED", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}
