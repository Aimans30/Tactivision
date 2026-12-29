"""HTTP routes for video jobs. Processing happens in the worker process, never here.

There is no authentication: this is a local, single-user tool.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from tactivision.video_analysis import config, models
from tactivision.video_analysis.jobs import JobStore
from tactivision.video_analysis.validate import InvalidVideo, probe

router = APIRouter(prefix="/api/video", tags=["video"])

# The only files a client may download. The uploaded source is deliberately not one.
ARTIFACTS = {
    "annotated.webm": "video/webm",
    "timeline.json": "application/json",
    "summary.json": "application/json",
    "poses.jsonl": "application/x-ndjson",
}


def get_store() -> JobStore:
    return JobStore()


def same_origin(request: Request) -> None:
    """Refuse state-changing requests sent by a page from another site."""
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "cross-origin request refused")


def _require_enabled() -> None:
    if not config.uploads_enabled():
        raise HTTPException(503, "Video uploads are disabled on this deployment.")


def _job(store: JobStore, job_id: str) -> dict:
    try:
        return store.get(job_id)
    except KeyError:
        raise HTTPException(404, "unknown job") from None


def _public(job: dict) -> dict:
    out = {k: v for k, v in job.items() if k != "extension"}
    if job["status"] == "succeeded":
        out["artifacts"] = {
            name: f"/api/video/jobs/{job['job_id']}/artifacts/{name}" for name in ARTIFACTS
        }
    return out


@router.get("/status")
def status(store: JobStore = Depends(get_store)) -> dict:
    return {
        "uploads_enabled": config.uploads_enabled(),
        "worker_running": store.worker_alive(),
        "models_present": not models.missing_weights(),
        "limits": {
            "max_upload_mb": config.max_upload_bytes() // (1024 * 1024),
            "max_seconds": config.MAX_SECONDS,
            "extensions": list(config.ALLOWED_EXTENSIONS),
        },
    }


async def _receive(request: Request, target: Path) -> None:
    """Stream the body to ``target``, stopping as soon as it passes the size limit."""
    limit = config.max_upload_bytes()
    too_large = HTTPException(413, f"The file is larger than {limit // (1024 * 1024)} MB.")
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise too_large
    received = 0
    with target.open("wb") as handle:
        async for chunk in request.stream():
            received += len(chunk)
            if received > limit:
                raise too_large
            handle.write(chunk)


@router.post("/jobs", status_code=202, dependencies=[Depends(same_origin)])
async def create_job(
    request: Request,
    filename: str = Query(..., min_length=1, max_length=255),
    x: float | None = Query(None, ge=0, le=1, description="clicked point, fraction of width"),
    y: float | None = Query(None, ge=0, le=1, description="fraction of height"),
    t: float | None = Query(None, ge=0, le=config.MAX_SECONDS, description="seconds"),
    store: JobStore = Depends(get_store),
) -> dict:
    """The request body is the video file itself, as ``application/octet-stream``.

    ``x``, ``y`` and ``t`` (where and when the user clicked the batter) are required.
    """
    _require_enabled()
    # A content type that a cross-site form cannot send.
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/octet-stream":
        raise HTTPException(415, "send the file as application/octet-stream")
    name = re.sub(r"[^A-Za-z0-9._ -]+", "_", re.split(r"[\\/]", filename)[-1])[-120:]
    extension = Path(name).suffix.lower()
    if extension not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            400, "Unsupported video type. Allowed: " + ", ".join(config.ALLOWED_EXTENSIONS)
        )
    if x is None or y is None or t is None:
        raise HTTPException(400, "Select the batter first: x, y and t are all required.")
    if store.pending() >= config.MAX_PENDING_JOBS:
        raise HTTPException(429, "Too many videos are already waiting.")

    incoming = store.root / "incoming"
    incoming.mkdir(exist_ok=True)
    partial = incoming / f"{uuid.uuid4().hex}{extension}"
    try:
        await _receive(request, partial)
        video = await run_in_threadpool(probe, partial, extension)
        if video["duration_seconds"] is not None and t > video["duration_seconds"]:
            raise InvalidVideo("The selected time is after the end of the video.")
        job = store.create(
            partial, filename=name, extension=extension, video=video,
            selection={"x": x, "y": y, "t": t},
        )
    except InvalidVideo as exc:
        raise HTTPException(400, str(exc)) from None
    finally:
        partial.unlink(missing_ok=True)
    return _public(job)


@router.get("/jobs")
def list_jobs(store: JobStore = Depends(get_store)) -> dict:
    return {"jobs": [_public(j) for j in store.list()]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, store: JobStore = Depends(get_store)) -> dict:
    # So that a dead worker's job does not look busy until another worker starts.
    store.recover_interrupted()
    return _public(_job(store, job_id))


@router.post("/jobs/{job_id}/retry", dependencies=[Depends(same_origin)])
def retry_job(job_id: str, store: JobStore = Depends(get_store)) -> dict:
    _require_enabled()
    _job(store, job_id)
    try:
        return _public(store.retry(job_id))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("/jobs/{job_id}/artifacts/{name}")
def artifact(job_id: str, name: str, store: JobStore = Depends(get_store)):
    job = _job(store, job_id)
    media_type = ARTIFACTS.get(name)
    if media_type is None or job["status"] != "succeeded":
        raise HTTPException(404, "no such artifact")
    path = store.attempt_dir(job_id, job["attempt"]) / name
    if not path.is_file():
        raise HTTPException(404, "no such artifact")
    return FileResponse(path, media_type=media_type, filename=name,
                        content_disposition_type="inline")
