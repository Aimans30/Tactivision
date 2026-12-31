"""Who may spend the Gemini quota, and how much of it.

One shared bearer token and limits for the whole server (not per caller): there is one owner
and one quota. Counts live in SQLite so a restart or a second process does not reset them.
"""

from __future__ import annotations

import hmac
import sqlite3
import time
from contextlib import contextmanager

from tactivision.analyst import config

_DAY = 86_400


class LimitReached(Exception):
    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = max(1, retry_after)


def authorized(authorization: str | None) -> bool:
    expected = config.access_token()
    scheme, _, given = (authorization or "").partition(" ")
    if not expected or scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(given.strip().encode("utf-8"), expected.encode("utf-8"))


@contextmanager
def _database():
    path = config.usage_db()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS calls "
            "(id INTEGER PRIMARY KEY, ts REAL NOT NULL, tokens INTEGER NOT NULL DEFAULT 0)"
        )
        yield con
    finally:
        con.close()


def _tokens_today(con: sqlite3.Connection, now: float) -> int:
    start = now - now % _DAY  # UTC midnight
    return con.execute("SELECT coalesce(sum(tokens), 0) FROM calls WHERE ts >= ?",
                       [start]).fetchone()[0]


def reserve(now: float | None = None) -> int:
    """Count one question against the limits before anything is sent to the provider."""
    now = time.time() if now is None else now
    start = now - now % _DAY
    until_tomorrow = int(start + _DAY - now) + 1
    per_minute, per_day, budget = config.per_minute(), config.per_day(), config.tokens_per_day()
    with _database() as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            recent, oldest = con.execute(
                "SELECT count(*), min(ts) FROM calls WHERE ts > ?", [now - 60]
            ).fetchone()
            if recent >= per_minute:
                wait = int(oldest + 60 - now) + 1 if oldest else 60
                raise LimitReached("Too many questions this minute.", wait)
            (today,) = con.execute("SELECT count(*) FROM calls WHERE ts >= ?", [start]).fetchone()
            if today >= per_day:
                raise LimitReached("The daily question limit is used up.", until_tomorrow)
            if _tokens_today(con, now) >= budget:
                raise LimitReached("The daily token budget is used up.", until_tomorrow)
            con.execute("DELETE FROM calls WHERE ts < ?", [now - 2 * _DAY])
            call_id = con.execute("INSERT INTO calls (ts) VALUES (?)", [now]).lastrowid
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
    return call_id


def record_tokens(call_id: int, tokens: int) -> None:
    with _database() as con:
        con.execute("UPDATE calls SET tokens = tokens + ? WHERE id = ?", [max(0, tokens), call_id])


def budget_left(now: float | None = None) -> bool:
    with _database() as con:
        return _tokens_today(con, time.time() if now is None else now) < config.tokens_per_day()
