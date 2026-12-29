"""Job lifecycle, concurrency, recovery and the worker, without any model."""

from __future__ import annotations

import threading
import time

import pytest

from tactivision.video_analysis import config, worker
from tactivision.video_analysis.jobs import JobStore
from tactivision.video_analysis.validate import InvalidVideo


def _add(store: JobStore, name: str = "clip.mp4") -> dict:
    incoming = store.root / f"incoming-{time.perf_counter_ns()}.mp4"
    incoming.write_bytes(b"video")
    return store.create(incoming, filename=name, extension=".mp4", video={"fps": 25})


@pytest.fixture
def store(tmp_path) -> JobStore:
    return JobStore(tmp_path / "video")


def test_lifecycle(store):
    job = _add(store)
    assert job["status"] == "queued" and job["attempt"] == 0
    assert store.source_path(job).read_bytes() == b"video"
    claimed = store.claim()
    assert claimed["job_id"] == job["job_id"] and claimed["attempt"] == 1
    assert "claim" not in store.get(job["job_id"])
    assert store.heartbeat(job["job_id"], claimed["claim"], progress=0.4, stage="working")
    assert store.get(job["job_id"])["progress"] == 0.4
    assert store.succeed(job["job_id"], claimed["claim"])
    assert store.get(job["job_id"])["status"] == "succeeded"
    assert store.claim() is None
    # A finished job can no longer be written to or retried.
    assert not store.fail(job["job_id"], claimed["claim"], "late")
    with pytest.raises(ValueError):
        store.retry(job["job_id"])


def test_state_survives_reopening(store):
    job = _add(store)
    assert JobStore(store.root).get(job["job_id"])["status"] == "queued"


def test_concurrent_workers_never_claim_the_same_job(store):
    ids = {_add(store)["job_id"] for _ in range(24)}
    taken: list[str] = []
    errors: list[Exception] = []

    def drain():
        mine = JobStore(store.root)
        try:
            while job := mine.claim():
                taken.append(job["job_id"])
                mine.succeed(job["job_id"], job["claim"])
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=drain) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert sorted(taken) == sorted(ids)


def test_interrupted_job_is_requeued_then_failed_and_can_be_retried(store):
    job_id = _add(store)["job_id"]
    later = time.time() + config.LEASE_SECONDS + 1
    for _ in range(config.MAX_INTERRUPTIONS):
        store.claim()  # and the worker dies
        store.recover_interrupted(now=later)
        assert store.get(job_id)["status"] == "queued"
    store.claim()
    store.recover_interrupted(now=later)
    failed = store.get(job_id)
    assert failed["status"] == "failed" and "interrupted" in failed["error"]

    assert store.retry(job_id)["status"] == "queued"
    assert store.claim()["attempt"] == config.MAX_INTERRUPTIONS + 2  # a fresh folder


def test_a_live_job_is_not_recovered(store):
    job_id = _add(store)["job_id"]
    store.claim()
    store.recover_interrupted()
    assert store.get(job_id)["status"] == "running"


def test_a_worker_that_lost_its_job_cannot_write_to_it(store):
    job_id = _add(store)["job_id"]
    old = store.claim()
    store.recover_interrupted(now=time.time() + config.LEASE_SECONDS + 1)
    new = store.claim()
    assert not store.heartbeat(job_id, old["claim"], progress=0.9)
    assert not store.succeed(job_id, old["claim"])
    assert not store.fail(job_id, old["claim"], "stale")
    assert store.succeed(job_id, new["claim"])
    assert store.attempt_dir(job_id, old["attempt"]) != store.attempt_dir(job_id, new["attempt"])


def test_job_ids_cannot_be_used_as_paths(store):
    for bad in ("..", "../x", "a" * 31, "A" * 32, "0" * 32 + "/.."):
        with pytest.raises(KeyError):
            store.get(bad)
        with pytest.raises(KeyError):
            store.job_dir(bad)


def test_worker_success(store):
    job_id = _add(store)["job_id"]

    def analyzer(source, out_dir, *, selection, progress):
        progress(0.5, "half")
        out_dir.mkdir(parents=True)
        (out_dir / "summary.json").write_text("{}")
        return {}

    assert worker.run_one(store, analyzer)
    assert store.get(job_id)["status"] == "succeeded"
    assert not worker.run_one(store, analyzer)


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (InvalidVideo("The video is longer than 120 seconds."), "longer than 120"),
        (OSError(r"cannot read C:\Users\someone\secret\file"), "OSError"),
    ],
)
def test_worker_failure_is_reported_without_paths_and_retry_works(store, error, shown):
    job_id = _add(store)["job_id"]

    def broken(*args, **kwargs):
        raise error

    worker.run_one(store, broken)
    job = store.get(job_id)
    assert job["status"] == "failed" and shown in job["error"]
    assert "Users" not in job["error"]
    store.retry(job_id)
    worker.run_one(store, lambda *a, **k: {})
    assert store.get(job_id)["status"] == "succeeded"


def test_heartbeat_keeps_a_slow_job_alive(store, monkeypatch):
    monkeypatch.setattr(config, "LEASE_SECONDS", 1.5)
    monkeypatch.setattr(config, "HEARTBEAT_SECONDS", 0.1)
    job_id = _add(store)["job_id"]
    seen = []

    def slow(*args, **kwargs):
        time.sleep(3)
        store.recover_interrupted()
        seen.append(store.get(job_id)["status"])

    worker.run_one(store, slow)
    assert seen == ["running"]
    assert store.get(job_id)["status"] == "succeeded"


def test_worker_stops_when_its_job_is_taken_over(store, monkeypatch):
    monkeypatch.setattr(config, "HEARTBEAT_SECONDS", 0.05)
    job_id = _add(store)["job_id"]
    steps = []

    def analyzer(source, out_dir, *, selection, progress):
        store.recover_interrupted(now=time.time() + config.LEASE_SECONDS + 1)
        for step in range(100):
            time.sleep(0.05)
            progress(0.1, "working")
            steps.append(step)

    worker.run_one(store, analyzer)
    assert len(steps) < 99
    assert store.get(job_id)["status"] == "queued"


def test_worker_presence(store):
    assert not store.worker_alive()
    store.worker_seen("w1")
    assert store.worker_alive()
