"""Decide whether an uploaded file is a video we are willing to process."""

from __future__ import annotations

from pathlib import Path

import cv2

from tactivision.video_analysis import config


class InvalidVideo(ValueError):
    """The message is safe to show to the user."""


def _container_matches(header: bytes, extension: str) -> bool:
    """Check the file's signature, so that e.g. a playlist renamed to .mp4 never reaches
    the decoder (which could be told to open other files or URLs)."""
    if extension in (".mp4", ".mov"):
        return header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")
    if extension in (".webm", ".mkv"):
        return header[:4] == b"\x1a\x45\xdf\xa3"
    if extension == ".avi":
        return header[:4] == b"RIFF" and header[8:12] == b"AVI "
    return False


def probe(path: Path, extension: str) -> dict:
    """Width, height, fps and (when the container reports it) duration."""
    if extension not in config.ALLOWED_EXTENSIONS:
        raise InvalidVideo(
            "Unsupported video type. Allowed: " + ", ".join(config.ALLOWED_EXTENSIONS)
        )
    with Path(path).open("rb") as handle:
        header = handle.read(16)
    if not header:
        raise InvalidVideo("The uploaded file is empty.")
    if not _container_matches(header, extension):
        raise InvalidVideo(f"The file is not a valid {extension} video.")

    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        if not ok or frame is None:
            raise InvalidVideo("The video could not be decoded.")
        height, width = frame.shape[:2]
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()

    if not 1 <= fps <= config.MAX_FPS:
        raise InvalidVideo("The video has no usable frame rate.")
    if width * height > config.MAX_PIXELS:
        raise InvalidVideo("The video is larger than 4K.")
    # Some containers report no frame count; the worker enforces the limit while decoding.
    duration = frames / fps if frames > 0 else None
    if duration is not None and duration > config.MAX_SECONDS + 1:
        raise InvalidVideo(f"The video is longer than {config.MAX_SECONDS} seconds.")
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_seconds": None if duration is None else round(duration, 2),
    }
