"""Upload validation, artifact access, tracking, timeline and the pipeline with stand-in models."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tactivision.video_analysis import api as video_api
from tactivision.video_analysis import config, pipeline, timeline, tracking, validate, worker
from tactivision.video_analysis.jobs import JobStore

app = importlib.import_module("tactivision.api.app").app
FPS = 10


def _video(path: Path, frames: int = 20, size: tuple[int, int] = (320, 240)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    for index in range(frames):
        writer.write(np.full((size[1], size[0], 3), 40 + index % 100, np.uint8))
    writer.release()
    return path


@pytest.fixture
def clip(tmp_path) -> bytes:
    return _video(tmp_path / "clip.mp4").read_bytes()


@pytest.fixture
def store(tmp_path, monkeypatch) -> JobStore:
    monkeypatch.setenv("TACTIVISION_VIDEO_DIR", str(tmp_path / "video"))
    monkeypatch.delenv("TACTIVISION_UPLOADS_ENABLED", raising=False)
    monkeypatch.delenv("TACTIVISION_MAX_UPLOAD_MB", raising=False)
    return JobStore()


@pytest.fixture
def client(store) -> TestClient:
    return TestClient(app)


def _upload(client, body: bytes, filename="clip.mp4", headers=None, **params):
    return client.post(
        "/api/video/jobs", params={"filename": filename, **params}, content=body,
        headers={"Content-Type": "application/octet-stream", **(headers or {})},
    )


def _leftovers(store: JobStore) -> list:
    return list((store.root / "incoming").glob("*"))


# ---------- uploads ----------

def test_upload_queues_a_job_without_processing_it(client, store, clip):
    response = _upload(client, clip, x=0.5, y=0.5, t=1)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["status"] == "queued" and "artifacts" not in job
    assert job["selection"] == {"x": 0.5, "y": 0.5, "t": 1.0}
    assert job["video"]["width"] == 320 and job["video"]["duration_seconds"] == 2.0
    assert client.get(f"/api/video/jobs/{job['job_id']}").json()["status"] == "queued"
    assert not _leftovers(store)


def test_uploaded_name_is_only_a_label(client, store, clip):
    job = _upload(client, clip, filename="..\\..\\evil<script>.MP4").json()
    assert job["filename"] == "evil_script_.MP4"
    stored = store.job_dir(job["job_id"])
    assert [p.name for p in stored.iterdir()] == ["source.mp4"]


@pytest.mark.parametrize(
    ("body", "filename", "status"),
    [
        (b"hello", "notes.txt", 400),
        (b"", "empty.mp4", 400),
        (b"#EXTM3U\nhttp://example.invalid/x.ts\n", "playlist.mp4", 400),
        (b"\x00\x00\x00\x18ftypmp42" + b"junk" * 64, "broken.mp4", 400),
    ],
)
def test_invalid_files_are_rejected_and_removed(client, store, body, filename, status):
    response = _upload(client, body, filename=filename)
    assert response.status_code == status, response.text
    assert str(store.root) not in response.text
    assert not _leftovers(store) and store.list() == []


def test_declared_size_over_the_limit_is_refused(client, store, monkeypatch, clip):
    monkeypatch.setenv("TACTIVISION_MAX_UPLOAD_MB", "0")
    assert _upload(client, clip).status_code == 413
    assert store.list() == []


def test_limit_is_enforced_while_receiving_when_no_size_is_declared(client, store, monkeypatch):
    monkeypatch.setenv("TACTIVISION_MAX_UPLOAD_MB", "1")
    sent = []

    def chunks():
        for _ in range(8):
            sent.append(1)
            yield b"x" * (512 * 1024)

    response = _upload(client, chunks())
    assert response.status_code == 413
    assert not _leftovers(store) and store.list() == []


def test_receiving_stops_at_the_limit(store, monkeypatch, tmp_path):
    import asyncio

    from fastapi import HTTPException

    monkeypatch.setenv("TACTIVISION_MAX_UPLOAD_MB", "1")
    consumed = []

    class Endless:
        headers: dict = {}

        async def stream(self):
            while True:
                consumed.append(1)
                yield b"x" * (256 * 1024)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(video_api._receive(Endless(), tmp_path / "part"))
    assert caught.value.status_code == 413
    assert len(consumed) == 5  # the first chunk past 1 MB
    assert (tmp_path / "part").stat().st_size <= 1024 * 1024


def test_long_videos_are_rejected(client, store, monkeypatch, clip):
    monkeypatch.setattr(config, "MAX_SECONDS", 0)
    response = _upload(client, clip)
    assert response.status_code == 400 and "longer" in response.json()["detail"]


@pytest.mark.parametrize(
    "params", [{"x": 0.5}, {"x": 2, "y": 0.5, "t": 1}, {"x": "nan", "y": 0.5, "t": 1}]
)
def test_bad_batter_points_are_rejected(client, clip, params):
    assert _upload(client, clip, **params).status_code in {400, 422}


def test_requests_a_foreign_page_could_send_are_refused(client, store, clip):
    assert _upload(client, clip, headers={"Origin": "http://evil.example"}).status_code == 403
    assert _upload(client, clip, headers={"Content-Type": "text/plain"}).status_code == 415
    assert _upload(client, clip, headers={"Origin": "http://testserver"}).status_code == 202


def test_uploads_can_be_disabled(client, monkeypatch, clip):
    monkeypatch.setenv("TACTIVISION_UPLOADS_ENABLED", "0")
    assert _upload(client, clip).status_code == 503
    assert client.get("/api/video/status").json()["uploads_enabled"] is False


def test_the_queue_is_bounded(client, monkeypatch, clip):
    monkeypatch.setattr(config, "MAX_PENDING_JOBS", 1)
    assert _upload(client, clip).status_code == 202
    assert _upload(client, clip).status_code == 429


# ---------- artifacts and retry ----------

def test_artifacts_only_for_finished_jobs_and_only_by_name(client, store, clip):
    job_id = _upload(client, clip).json()["job_id"]
    base = f"/api/video/jobs/{job_id}/artifacts"
    assert client.get(f"{base}/summary.json").status_code == 404
    assert client.post(f"/api/video/jobs/{job_id}/retry").status_code == 409

    def analyzer(source, out_dir, **kwargs):
        out_dir.mkdir(parents=True)
        for name in video_api.ARTIFACTS:
            (out_dir / name).write_text("{}")
        (out_dir / "private.txt").write_text("no")

    worker.run_one(store, analyzer)
    links = client.get(f"/api/video/jobs/{job_id}").json()["artifacts"]
    assert set(links) == set(video_api.ARTIFACTS)
    assert client.get(links["summary.json"]).status_code == 200
    ranged = client.get(links["annotated.webm"], headers={"Range": "bytes=0-0"})
    assert ranged.status_code == 206  # needed for seeking in the browser
    for name in ("private.txt", "source.mp4", "..%2Fsource.mp4", "%2E%2E%2Fsource.mp4",
                 "..%5Csource.mp4", "jobs.sqlite"):
        assert client.get(f"{base}/{name}").status_code == 404, name
    for bad in ("%2E%2E", "0" * 32, "..%2F.."):
        assert client.get(f"/api/video/jobs/{bad}/artifacts/summary.json").status_code == 404
        assert client.post(f"/api/video/jobs/{bad}/retry").status_code in {404, 405}


def test_the_status_route_reports_the_worker(client, store):
    assert client.get("/api/video/status").json()["worker_running"] is False
    store.worker_seen("w")
    assert client.get("/api/video/status").json()["worker_running"] is True


# ---------- tracking ----------

def _det(*boxes):
    return np.array([[*b, 0.9] for b in boxes]) if boxes else np.empty((0, 5))


def test_tracker_keeps_two_people_apart():
    frames = [_det((10 + i, 50, 50 + i, 150), (200 - i, 50, 240 - i, 150)) for i in range(10)]
    tracks = tracking.link(frames, FPS)
    assert sorted(len(t) for t in tracks) == [10, 10]


def test_batter_is_the_clicked_person_otherwise_a_labelled_guess():
    big, small = (120, 40, 200, 220), (10, 100, 40, 180)
    tracks = tracking.link([_det(big, small)] * 20, FPS)
    options = {"total": 20, "size": (320, 240), "fps": FPS}
    track, how = tracking.select_batter(tracks, **options)
    assert how["method"] == "guess" and tuple(track[0]) == big
    track, how = tracking.select_batter(
        tracks, selection={"x": 25 / 320, "y": 140 / 240, "t": 1}, **options
    )
    assert how["method"] == "click" and tuple(track[0]) == small
    _, how = tracking.select_batter(tracks, selection={"x": 0.99, "y": 0.01, "t": 1}, **options)
    assert how["method"] == "guess" and "No detected person" in how["note"]
    assert tracking.select_batter([], **options)[1]["method"] == "none"


def test_short_breaks_are_joined_and_gaps_are_counted():
    box = (100, 50, 140, 170)
    frames = [_det(box)] * 5 + [_det()] * 8 + [_det(box)] * 5  # longer than the tracker waits
    tracks = tracking.link(frames, FPS)
    assert len(tracks) == 2
    track, how = tracking.select_batter(tracks, total=18, size=(320, 240), fps=FPS)
    assert how["stitched"] == 1
    measured = tracking.continuity(track, 18, FPS)
    assert measured == {"frames_with_batter": 10, "tracked_fraction": round(10 / 18, 4),
                        "gaps": 1, "longest_gap_seconds": 0.8}


def test_a_distant_person_is_not_joined():
    frames = [_det((10, 50, 50, 170))] * 5 + [_det((250, 50, 290, 170))] * 5
    _, how = tracking.select_batter(
        tracking.link(frames, FPS), total=10, size=(320, 240), fps=FPS
    )
    assert how["stitched"] == 0


# ---------- timeline ----------

def _pose(wrist_x: float = 100.0, score: float = 0.9) -> np.ndarray:
    points = np.full((17, 3), (100.0, 100.0, score))
    points[[5, 6], 1], points[[11, 12], 1] = 60, 120  # torso of 60 pixels
    points[[9, 10], 0] = wrist_x
    return points


def test_timeline_describes_movement():
    poses = {i: _pose() for i in range(10)}
    poses |= {i: _pose(100 + 40 * (i - 9)) for i in range(10, 16)}  # 6.7 torso lengths/s
    poses |= {i: _pose(score=0.1) for i in range(16, 22)}
    events = timeline.build(set(poses), poses, 30, FPS)
    assert [e["type"] for e in events] == ["still", "fast_hands", "no_pose", "not_visible"]
    assert events[0]["start"] == 0 and events[-1]["end"] == 3.0
    assert all(a["end"] == b["start"] for a, b in zip(events, events[1:]))


# ---------- pipeline ----------

def _fake_detector(frame):
    return _det((100, 40, 180, 220))


def _fake_pose(frame, box):
    return _pose(140)


def test_pipeline_writes_a_playable_video_and_consistent_results(tmp_path):
    source = _video(tmp_path / "in.mp4")
    seen = []
    summary = pipeline.analyze(
        source, tmp_path / "out", detector=_fake_detector, pose=_fake_pose,
        progress=lambda fraction, stage: seen.append(fraction),
    )
    assert seen == sorted(seen) and 0 < seen[-1] <= 1
    assert summary["video"]["frames"] == 20
    assert summary["tracking"]["tracked_fraction"] == 1.0
    assert summary["pose"]["usable_fraction_of_tracked"] == 1.0
    capture = cv2.VideoCapture(str(tmp_path / "out" / "annotated.webm"))
    decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    assert decoded == 20
    assert (tmp_path / "out" / "annotated.webm").read_bytes()[:4] == b"\x1a\x45\xdf\xa3"
    lines = (tmp_path / "out" / "poses.jsonl").read_text().splitlines()
    assert len(lines) == 20 and len(json.loads(lines[0])["keypoints"]) == 17
    events = json.loads((tmp_path / "out" / "timeline.json").read_text())
    assert events[-1]["end"] == 2.0


def test_pipeline_enforces_the_length_limit_while_decoding(tmp_path, monkeypatch):
    source = _video(tmp_path / "in.mp4", frames=40)
    monkeypatch.setattr(config, "MAX_SECONDS", 1)
    with pytest.raises(validate.InvalidVideo, match="longer"):
        pipeline.analyze(source, tmp_path / "out", detector=_fake_detector, pose=_fake_pose)


def test_pipeline_with_nobody_in_view(tmp_path):
    source = _video(tmp_path / "in.mp4")
    summary = pipeline.analyze(
        source, tmp_path / "out", detector=lambda frame: _det(), pose=_fake_pose
    )
    assert summary["batter"]["method"] == "none"
    assert summary["pose"]["frames_estimated"] == 0


def test_static_pages(client):
    for path in ("/video/", "/video/video.js", "/video/video.css", "/cricket/"):
        assert client.get(path).status_code == 200
