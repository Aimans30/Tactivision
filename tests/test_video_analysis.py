"""Upload validation, artifact access, tracking, timeline and the pipeline with stand-in models."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tactivision.video_analysis import api as video_api
from tactivision.video_analysis import (
    config,
    models,
    pipeline,
    timeline,
    tracking,
    validate,
    worker,
)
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


CLICK = {"x": 140 / 320, "y": 130 / 240, "t": 1.0}  # inside the stand-in detector's box


def _upload(client, body: bytes, filename="clip.mp4", headers=None, omit=(), **params):
    query = {"filename": filename, **CLICK, **params}
    return client.post(
        "/api/video/jobs", params={k: v for k, v in query.items() if k not in omit}, content=body,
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
    "omit", [("x",), ("y",), ("t",), ("x", "y", "t")], ids=["x", "y", "t", "all"]
)
def test_an_upload_without_a_selected_batter_is_refused(client, store, clip, omit):
    response = _upload(client, clip, omit=omit)
    assert response.status_code == 400 and "Select the batter" in response.json()["detail"]
    assert store.list() == [] and not _leftovers(store)


@pytest.mark.parametrize(
    "params",
    [{"x": 2}, {"x": -0.1}, {"y": 1.5}, {"t": -1}, {"x": "nan"}, {"y": "inf"}, {"t": "abc"}],
)
def test_invalid_coordinates_are_refused(client, store, clip, params):
    assert _upload(client, clip, **params).status_code == 422
    assert store.list() == []


def test_a_selection_after_the_end_of_the_video_is_refused(client, store, clip):
    response = _upload(client, clip, t=5)  # the clip is 2 s long
    assert response.status_code == 400 and "after the end" in response.json()["detail"]
    assert store.list() == [] and not _leftovers(store)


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


# ---------- model sessions ----------

@pytest.mark.parametrize("kind", ["detector", "pose"])
def test_inference_threads_do_not_busy_wait(tmp_path, monkeypatch, kind):
    """Spinning threads made inference many times slower when cores were scarce."""
    onnxruntime = pytest.importorskip("onnxruntime")
    (tmp_path / models.WEIGHTS[kind]["file"]).write_bytes(b"weights")
    monkeypatch.setenv("TACTIVISION_VIDEO_MODELS", str(tmp_path))
    monkeypatch.setattr(models, "sha256", lambda path: models.WEIGHTS[kind]["sha256"])
    seen = {}

    def session(path, options=None, providers=None):
        seen.update(options=options, providers=providers)

    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    models._session(kind)
    assert seen["options"].get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert seen["providers"] == ["CPUExecutionProvider"]


def test_the_worker_turns_off_power_throttling_before_loading_models(store, monkeypatch):
    calls = []
    monkeypatch.setattr(worker.sys, "platform", "win32")
    monkeypatch.setattr(worker, "keep_full_speed", lambda: calls.append("speed") or True)
    monkeypatch.setattr(worker, "default_analyzer", lambda: calls.append("models"))
    worker.serve(store, once=True)
    assert calls == ["speed", "models"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows power throttling")
def test_windows_accepts_the_throttling_opt_out():
    assert worker.keep_full_speed() is True


# ---------- tracking ----------

def _det(*boxes):
    return np.array([[*b, 0.9] for b in boxes]) if boxes else np.empty((0, 5))


SIZE = (320, 240)
PLAYER = (100, 50, 140, 170)


def _click(x: float, y: float, t: float = 0.0) -> dict:
    return {"x": x / SIZE[0], "y": y / SIZE[1], "t": t}


def _followed(frames, at: int = 0, point=(120, 110)):
    start = tracking.anchor(frames, _click(*point, t=at / FPS), SIZE, FPS)
    track, before, after = tracking.follow(frames, *start, FPS)
    return track, before, after, tracking.report(track, before, after, len(frames), FPS)


def _moved(dx: float, dy: float = 0) -> tuple:
    return (PLAYER[0] + dx, PLAYER[1] + dy, PLAYER[2] + dx, PLAYER[3] + dy)


def test_the_clicked_person_is_followed_not_the_biggest():
    big, small = (120, 40, 200, 220), (10, 100, 40, 180)
    track, _, _, measured = _followed([_det(big, small)] * 20, point=(25, 140))
    assert tuple(track[0]) == small and len(track) == 20
    assert measured["status"] == "followed_whole_video"
    assert measured["followed_fraction"] == 1.0 and measured["gaps"] == 0


@pytest.mark.parametrize(
    ("frames", "point", "message"),
    [
        ([_det()] * 10, (120, 110), "No person"),
        ([_det(PLAYER)] * 10, (300, 20), "No person"),
        ([_det(PLAYER, (110, 30, 170, 200))] * 10, (120, 110), "More than one"),
        ([_det(PLAYER, (125, 60, 150, 170))] * 10, (105, 110), "overlaps"),
    ],
    ids=["empty-video", "background", "two-under-click", "crowded"],
)
def test_a_click_that_does_not_pick_out_one_person_is_rejected(frames, point, message):
    with pytest.raises(tracking.InvalidSelection, match=message):
        tracking.anchor(frames, _click(*point), SIZE, FPS)


def test_a_click_past_the_decoded_frames_is_rejected():
    with pytest.raises(tracking.InvalidSelection):
        tracking.anchor([_det(PLAYER)] * 10, _click(120, 110, t=30), SIZE, FPS)


def test_following_runs_backwards_from_a_click_in_the_middle():
    frames = [_det(_moved(3 * i)) for i in range(20)]
    track, before, after, _ = _followed(frames, at=12, point=(156, 110))
    assert len(track) == 20 and before is None and after is None


@pytest.mark.parametrize(
    ("second", "reason"),
    [
        ([PLAYER, _moved(6)], "ambiguous"),
        ([PLAYER, (125, 60, 150, 170)], "overlap"),
        ([(85, 30, 155, 210)], "size"),
    ],
)
def test_an_uncertain_frame_ends_the_track_for_good(second, reason):
    # After the trouble a lone person is back in the same place: possibly someone else.
    frames = [_det(PLAYER)] * 5 + [_det(*second)] + [_det(PLAYER)] * 5
    track, _, after, measured = _followed(frames)
    assert after == {"frame": 5, "reason": reason}
    assert max(track) == 4 and measured["status"] == "lost"
    assert measured["lost_after"] == {"time": 0.5, "reason": tracking.REASONS[reason]}
    assert measured["followed_until"] == 0.5


def test_a_player_crossing_in_front_is_not_followed():
    batter = [_det(PLAYER, (230 - 10 * i, 50, 270 - 10 * i, 170)) for i in range(20)]
    track, _, after, _ = _followed(batter)
    assert after["reason"] in {"overlap", "ambiguous"}
    assert all(tuple(box) == PLAYER for box in track.values())
    assert max(track) < after["frame"]


def test_a_loss_before_the_click_is_reported_too():
    frames = [_det(PLAYER)] * 5 + [_det(PLAYER, _moved(6))] + [_det(PLAYER)] * 5
    track, before, after, measured = _followed(frames, at=10)
    assert before == {"frame": 5, "reason": "ambiguous"} and after is None
    assert min(track) == 6 and measured["followed_from"] == 0.6


def test_a_short_miss_is_recovered_and_reported_as_a_gap():
    frames = [_det(PLAYER)] * 5 + [_det()] * 3 + [_det(_moved(18))] * 5
    track, _, after, measured = _followed(frames)
    assert after is None and set(track) == {*range(5), *range(8, 13)}
    assert measured["gaps"] == 1 and measured["longest_gap_seconds"] == 0.3


def test_a_long_miss_is_a_loss_even_if_someone_returns_to_the_spot():
    frames = [_det(PLAYER)] * 5 + [_det()] * 8 + [_det(PLAYER)] * 5
    track, _, after, measured = _followed(frames)
    assert after == {"frame": 5, "reason": "missing"}
    assert max(track) == 4 and measured["frames_followed"] == 5


def test_no_recovery_onto_someone_far_from_where_the_player_was():
    frames = [_det(PLAYER)] * 5 + [_det()] * 2 + [_det(_moved(150))] * 10
    track, _, after, _ = _followed(frames)
    assert max(track) == 4 and after["reason"] == "missing"


def test_a_small_distant_person_passing_behind_does_not_end_the_track():
    frames = [_det(PLAYER, (105, 60, 120, 100))] * 10
    track, _, after, _ = _followed(frames, point=(135, 150))
    assert len(track) == 10 and after is None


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
    assert [e["type"] for e in events] == ["still", "fast_hands", "no_pose", "gap"]
    assert events[0]["start"] == 0 and events[-1]["end"] == 3.0
    assert all(a["end"] == b["start"] for a, b in zip(events, events[1:]))


def test_timeline_keeps_losses_and_gaps_apart():
    present = set(range(3, 10)) | set(range(11, 20))
    poses = {i: _pose() for i in present}
    events = timeline.build(present, poses, 30, FPS, lost_until=3, lost_from=20)
    assert [(e["type"], e["start"], e["end"]) for e in events] == [
        ("lost", 0.0, 0.3), ("still", 0.3, 1.0), ("gap", 1.0, 1.1),
        ("still", 1.1, 2.0), ("lost", 2.0, 3.0),
    ]


# ---------- pipeline ----------

def _fake_detector(frame):
    return _det((100, 40, 180, 220))


def _fake_pose(frame, box):
    return _pose(140)


def _analyze(tmp_path, source, selection=CLICK, detector=_fake_detector, **kwargs):
    return pipeline.analyze(
        source, tmp_path / "out", detector=detector, pose=_fake_pose,
        selection=selection, **kwargs,
    )


def test_pipeline_writes_a_playable_video_and_consistent_results(tmp_path):
    seen = []
    summary = _analyze(
        tmp_path, _video(tmp_path / "in.mp4"),
        progress=lambda fraction, stage: seen.append(fraction),
    )
    assert seen == sorted(seen) and 0 < seen[-1] <= 1
    assert summary["video"]["frames"] == 20
    assert summary["selection"] == {**CLICK, "frame": 10, "box": [100, 40, 180, 220]}
    assert summary["tracking"]["status"] == "followed_whole_video"
    assert summary["tracking"]["followed_fraction"] == 1.0
    assert summary["pose"]["usable_fraction_of_followed"] == 1.0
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


def test_pipeline_produces_no_pose_after_tracking_is_lost(tmp_path):
    calls = []

    def detector(frame):
        calls.append(1)
        second = [(110, 40, 190, 220)] if len(calls) > 15 else []
        return _det((100, 40, 180, 220), *second)

    summary = _analyze(tmp_path, _video(tmp_path / "in.mp4"), detector=detector)
    assert summary["tracking"]["status"] == "lost"
    assert summary["tracking"]["lost_after"]["time"] == 1.5
    assert summary["pose"]["frames_estimated"] == 15
    lines = (tmp_path / "out" / "poses.jsonl").read_text().splitlines()
    assert max(json.loads(line)["frame"] for line in lines) == 14
    events = json.loads((tmp_path / "out" / "timeline.json").read_text())
    assert events[-1] == {"type": "lost", "label": "Tracking lost: not followed",
                          "start": 1.5, "end": 2.0}


@pytest.mark.parametrize("selection", [None, {}])
def test_pipeline_will_not_run_without_a_selection(tmp_path, selection):
    def detector(frame):
        raise AssertionError("must not be processed")

    with pytest.raises(validate.InvalidVideo, match="No batter was selected"):
        _analyze(tmp_path, _video(tmp_path / "in.mp4"), selection, detector)
    assert not (tmp_path / "out").exists()


def test_a_bad_click_fails_before_the_rest_of_the_video_is_processed(tmp_path):
    calls = []

    def detector(frame):
        calls.append(1)
        return _det()

    source = _video(tmp_path / "in.mp4", frames=60)
    with pytest.raises(tracking.InvalidSelection, match="No person"):
        _analyze(tmp_path, source, {**CLICK, "t": 1.0}, detector)
    assert len(calls) == 13  # up to 0.2 s past the click
    assert not (tmp_path / "out" / "annotated.webm").exists()


def test_a_bad_click_is_shown_to_the_user_on_the_failed_job(client, store, clip):
    job_id = _upload(client, clip, x=0.99, y=0.01).json()["job_id"]

    def analyzer(source, out_dir, *, selection, progress):
        return pipeline.analyze(
            source, out_dir, detector=_fake_detector, pose=_fake_pose,
            selection=selection, progress=progress,
        )

    worker.run_one(store, analyzer)
    job = client.get(f"/api/video/jobs/{job_id}").json()
    assert job["status"] == "failed" and "No person was detected" in job["error"]
    assert "artifacts" not in job


def test_pipeline_enforces_the_length_limit_while_decoding(tmp_path, monkeypatch):
    source = _video(tmp_path / "in.mp4", frames=40)
    monkeypatch.setattr(config, "MAX_SECONDS", 1)
    with pytest.raises(validate.InvalidVideo, match="longer"):
        _analyze(tmp_path, source)


def test_static_pages(client):
    for path in ("/video/", "/video/video.js", "/video/video.css", "/cricket/"):
        assert client.get(path).status_code == 200
    page = client.get("/video/").text
    assert 'id="send" disabled' in page  # nothing can be sent before a batter is selected
