"""Run queued video jobs, one at a time, outside the web server process."""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from tactivision.video_analysis import config, pipeline
from tactivision.video_analysis.jobs import JobStore
from tactivision.video_analysis.validate import InvalidVideo

log = logging.getLogger("tactivision.video_worker")

Analyzer = Callable[..., dict]


class LostJob(Exception):
    """Another worker took the job over; stop writing."""


def default_analyzer() -> Analyzer:
    """Load the models once and reuse them for every job."""
    from tactivision.video_analysis.models import Detector, PoseModel

    detector, pose = Detector(), PoseModel()

    def run(source: Path, out_dir: Path, **options) -> dict:
        return pipeline.analyze(source, out_dir, detector=detector, pose=pose, **options)

    return run


def run_one(store: JobStore, analyzer: Analyzer) -> bool:
    """Claim and process one job. ``False`` when the queue is empty."""
    job = store.claim()
    if job is None:
        return False
    job_id, claim = job["job_id"], job["claim"]
    state = {"progress": 0.0, "stage": "starting"}
    stop, lost = threading.Event(), threading.Event()

    def beat() -> None:
        while not stop.wait(min(config.HEARTBEAT_SECONDS, 1)):
            try:
                if not store.heartbeat(job_id, claim, **state):
                    lost.set()
                    return
            except Exception:  # a busy database must not end the heartbeat
                log.exception("heartbeat failed for %s", job_id)

    def progress(fraction: float, stage: str) -> None:
        if lost.is_set():
            raise LostJob
        state.update(progress=fraction, stage=stage)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        analyzer(
            store.source_path(job), store.attempt_dir(job_id, job["attempt"]),
            selection=job["selection"], progress=progress,
        )
        if not store.succeed(job_id, claim):
            log.warning("job %s was taken over; result discarded", job_id)
    except LostJob:
        log.warning("job %s was taken over; stopping", job_id)
    except InvalidVideo as exc:
        store.fail(job_id, claim, str(exc))
    except Exception as exc:
        # The details may contain file paths, so they stay in the worker log.
        log.exception("job %s failed", job_id)
        store.fail(job_id, claim,
                   f"Processing failed ({type(exc).__name__}). See the worker log.")
    finally:
        stop.set()
        thread.join(timeout=10)
    return True


def keep_full_speed() -> bool:
    """On Windows, opt this process out of execution-speed power throttling.

    Windows may confine a background process such as this worker to the efficiency cores,
    which made processing many times slower: see docs/VIDEO.md. ``False`` if not applied.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control_mask", wintypes.ULONG),
                    ("state_mask", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
    ]
    # Control execution speed (1) and leave its throttling off (0).
    state = Throttling(1, 1, 0)
    return bool(kernel.SetProcessInformation(
        kernel.GetCurrentProcess(), 4,  # ProcessPowerThrottling
        ctypes.byref(state), ctypes.sizeof(state),
    ))


def serve(store: JobStore, *, once: bool = False, poll_seconds: float = 1.0) -> None:
    if sys.platform == "win32" and not keep_full_speed():
        log.warning("could not turn off power throttling; processing may be slow")
    analyzer = default_analyzer()
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    stop = threading.Event()

    def present() -> None:
        while True:
            try:
                store.worker_seen(worker_id)
            except Exception:
                log.exception("could not record the worker heartbeat")
            if stop.wait(config.HEARTBEAT_SECONDS):
                return

    threading.Thread(target=present, daemon=True).start()
    log.info("video worker ready; queue in %s", store.root)
    try:
        while True:
            if not run_one(store, analyzer):
                if once:
                    return
                time.sleep(poll_seconds)
    finally:
        stop.set()
