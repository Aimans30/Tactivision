"""Persistent job queue in SQLite, shared by the API and worker processes.

A job is ``queued``, ``running``, ``succeeded`` or ``failed``. A worker claims a job with a
fresh token and must keep its heartbeat current; every later write needs that token, so a
worker that lost its job cannot overwrite whoever took it over. Each attempt gets a new
number and therefore its own output folder.
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from tactivision.video_analysis import config

_JOB_ID = re.compile(r"[0-9a-f]{32}")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    extension TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT '',
    progress REAL NOT NULL DEFAULT 0,
    error TEXT,
    attempt INTEGER NOT NULL DEFAULT 0,
    interruptions INTEGER NOT NULL DEFAULT 0,
    claim TEXT,
    heartbeat REAL,
    selection TEXT,
    video TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS workers (worker_id TEXT PRIMARY KEY, heartbeat REAL NOT NULL);
"""


class JobStore:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root else config.data_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "jobs.sqlite"
        with self._connect() as con:
            con.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            yield con
        finally:
            con.close()

    @contextmanager
    def _write(self):
        """A transaction that holds the write lock from its first statement."""
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            con.execute("COMMIT")

    # ---------- locations ----------

    def job_dir(self, job_id: str) -> Path:
        if not _JOB_ID.fullmatch(job_id):
            raise KeyError("unknown job")
        return self.root / "jobs" / job_id

    def source_path(self, job: dict) -> Path:
        return self.job_dir(job["job_id"]) / f"source{job['extension']}"

    def attempt_dir(self, job_id: str, attempt: int) -> Path:
        return self.job_dir(job_id) / f"attempt_{int(attempt)}"

    # ---------- API side ----------

    def create(
        self, incoming: Path, *, filename: str, extension: str, video: dict,
        selection: dict | None = None,
    ) -> dict:
        """Take ownership of the uploaded file and queue it."""
        job_id = uuid.uuid4().hex
        folder = self.job_dir(job_id)
        folder.mkdir(parents=True)
        try:
            shutil.move(str(incoming), folder / f"source{extension}")
            now = time.time()
            with self._write() as con:
                con.execute(
                    "INSERT INTO jobs (job_id, filename, extension, status, selection, video, "
                    "created_at, updated_at) VALUES (?, ?, ?, 'queued', ?, ?, ?, ?)",
                    [job_id, filename, extension, json.dumps(selection), json.dumps(video),
                     now, now],
                )
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self.get(job_id)

    def get(self, job_id: str) -> dict:
        if not _JOB_ID.fullmatch(job_id):
            raise KeyError("unknown job")
        with self._connect() as con:
            row = con.execute("SELECT * FROM jobs WHERE job_id = ?", [job_id]).fetchone()
        if row is None:
            raise KeyError("unknown job")
        return _job(row)

    def list(self, limit: int = 20) -> list[dict]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", [limit]
            ).fetchall()
        return [_job(r) for r in rows]

    def pending(self) -> int:
        with self._connect() as con:
            (count,) = con.execute(
                "SELECT count(*) FROM jobs WHERE status IN ('queued', 'running')"
            ).fetchone()
        return count

    def retry(self, job_id: str) -> dict:
        self.get(job_id)
        with self._write() as con:
            changed = con.execute(
                "UPDATE jobs SET status = 'queued', stage = '', progress = 0, error = NULL, "
                "interruptions = 0, claim = NULL, updated_at = ? "
                "WHERE job_id = ? AND status = 'failed'",
                [time.time(), job_id],
            ).rowcount
        if not changed:
            raise ValueError("only a failed job can be retried")
        return self.get(job_id)

    # ---------- worker side ----------

    def recover_interrupted(self, now: float | None = None) -> None:
        """Requeue (or finally fail) running jobs whose worker stopped reporting."""
        with self._write() as con:
            self._recover(con, time.time() if now is None else now)

    def _recover(self, con: sqlite3.Connection, now: float) -> None:
        stale = now - config.LEASE_SECONDS
        con.execute(
            "UPDATE jobs SET status = 'failed', claim = NULL, updated_at = ?, "
            "error = 'Processing was interrupted repeatedly. Retry to try again.' "
            "WHERE status = 'running' AND heartbeat < ? AND interruptions >= ?",
            [now, stale, config.MAX_INTERRUPTIONS],
        )
        con.execute(
            "UPDATE jobs SET status = 'queued', claim = NULL, progress = 0, stage = '', "
            "interruptions = interruptions + 1, updated_at = ? "
            "WHERE status = 'running' AND heartbeat < ?",
            [now, stale],
        )

    def claim(self) -> dict | None:
        """Take the oldest queued job, or ``None``. Safe with several workers."""
        now = time.time()
        with self._write() as con:
            self._recover(con, now)
            row = con.execute(
                "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            con.execute(
                "UPDATE jobs SET status = 'running', claim = ?, heartbeat = ?, progress = 0, "
                "stage = 'starting', error = NULL, attempt = attempt + 1, updated_at = ? "
                "WHERE job_id = ?",
                [secrets.token_hex(8), now, now, row["job_id"]],
            )
            claimed = con.execute(
                "SELECT * FROM jobs WHERE job_id = ?", [row["job_id"]]
            ).fetchone()
        return _job(claimed) | {"claim": claimed["claim"]}

    def _update_claimed(self, job_id: str, claim: str, assignments: str, values: list) -> bool:
        with self._write() as con:
            return bool(con.execute(
                f"UPDATE jobs SET {assignments}, updated_at = ? "
                "WHERE job_id = ? AND claim = ? AND status = 'running'",
                [*values, time.time(), job_id, claim],
            ).rowcount)

    def heartbeat(
        self, job_id: str, claim: str, *, progress: float | None = None, stage: str | None = None
    ) -> bool:
        """``False`` means this worker no longer owns the job and must stop."""
        return self._update_claimed(
            job_id, claim,
            "heartbeat = ?, progress = coalesce(?, progress), stage = coalesce(?, stage)",
            [time.time(), progress, stage],
        )

    def succeed(self, job_id: str, claim: str) -> bool:
        return self._update_claimed(
            job_id, claim, "status = 'succeeded', progress = 1, stage = 'done', claim = NULL", []
        )

    def fail(self, job_id: str, claim: str, error: str) -> bool:
        return self._update_claimed(
            job_id, claim, "status = 'failed', claim = NULL, error = ?", [error[:300]]
        )

    def worker_seen(self, worker_id: str) -> None:
        with self._write() as con:
            con.execute(
                "INSERT INTO workers VALUES (?, ?) "
                "ON CONFLICT (worker_id) DO UPDATE SET heartbeat = excluded.heartbeat",
                [worker_id, time.time()],
            )

    def worker_alive(self) -> bool:
        with self._connect() as con:
            (latest,) = con.execute("SELECT max(heartbeat) FROM workers").fetchone()
        return latest is not None and time.time() - latest < config.LEASE_SECONDS


def _job(row: sqlite3.Row) -> dict:
    """The public view of a row: no claim token or internal timestamps."""
    return {
        "job_id": row["job_id"],
        "filename": row["filename"],
        "extension": row["extension"],
        "status": row["status"],
        "stage": row["stage"],
        "progress": round(row["progress"], 3),
        "error": row["error"],
        "attempt": row["attempt"],
        "selection": json.loads(row["selection"] or "null"),
        "video": json.loads(row["video"]),
        "created_at": row["created_at"],
    }
