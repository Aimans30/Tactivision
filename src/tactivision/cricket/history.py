"""Daily cumulative player, venue and league history, precomputed for delivery features.

Each table row holds totals up to and including ``day``, where a match counts on the
last day it was played. Cricsheet has no start times, so "an earlier date" does not
prove a match had finished: one dated the previous day in a western time zone can still
be in progress. Readers therefore require ``day < start_date - EMBARGO_DAYS``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb

# Full calendar days required between the end of a match and the start of one that
# may use it. One day covers the time-zone spread of cricket venues.
EMBARGO_DAYS = 1

_NOT_TEAM_WICKET = "('retired hurt', 'retired not out', 'retired out', 'timed out')"
_BOWLER_KINDS = "('bowled', 'caught', 'lbw', 'stumped', 'caught and bowled', 'hit wicket')"


def balls_ctes(deliveries: str, wickets: str) -> str:
    """CTEs ``pop``, ``dismissals`` and ``balls`` over the named source relations."""
    return f"""
    pop AS (
        SELECT * FROM matches
        WHERE gender = 'male' AND match_type IN ('T20', 'IT20') AND balls_per_over = 6
          AND match_id IN (SELECT match_id FROM {deliveries})
    ),
    dismissals AS (
        SELECT w.match_id, w.innings_no, w.seq,
               max((w.kind NOT IN {_NOT_TEAM_WICKET})::INT) AS team_wicket,
               max((w.kind NOT IN ('retired hurt', 'retired not out'))::INT) AS state_wicket,
               max((w.kind NOT IN {_NOT_TEAM_WICKET} AND w.player_out_id = d.batter_id)::INT)
                   AS striker_out,
               max((w.kind IN {_BOWLER_KINDS})::INT) AS bowler_wicket
        FROM {wickets} w JOIN {deliveries} d USING (match_id, innings_no, seq)
        GROUP BY ALL
    ),
    balls AS (
        SELECT d.*, m.start_date, m.end_date, m.venue, m.team_type, i.penalty_runs_pre, i.target_runs,
               (d.wides = 0 AND d.noballs = 0)::INT AS legal,
               (d.runs_batter IN (4, 6) AND NOT d.non_boundary)::INT AS boundary,
               coalesce(w.team_wicket, 0) AS team_wicket,
               coalesce(w.state_wicket, 0) AS state_wicket,
               coalesce(w.striker_out, 0) AS striker_out,
               coalesce(w.bowler_wicket, 0) AS bowler_wicket
        FROM {deliveries} d
        JOIN pop m USING (match_id)
        JOIN innings i USING (match_id, innings_no)
        LEFT JOIN dismissals w USING (match_id, innings_no, seq)
        WHERE NOT i.super_over AND d.innings_no <= 2
    )"""


# table -> (key columns, per-ball aggregates)
_TABLES = {
    "history_batter": (
        {"batter_id": "batter_id"},
        {"n": "(wides = 0)::INT", "runs": "runs_batter", "outs": "striker_out",
         "boundaries": "boundary"},
    ),
    "history_bowler": (
        {"bowler_id": "bowler_id"},
        {"n": "legal", "runs": "runs_batter + wides + noballs", "wkts": "bowler_wicket"},
    ),
    "history_venue": ({"venue_key": "coalesce(venue, '')"}, {"n": "1", "runs": "runs_total"}),
}


def code_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_history(con: duckdb.DuckDBPyConnection) -> None:
    """(Re)create the history tables from the full data."""
    con.execute(
        "CREATE OR REPLACE TEMP TABLE history_balls AS WITH "
        + balls_ctes("deliveries", "wickets")
        + " SELECT * FROM balls"
    )
    for table, (keys, values) in _TABLES.items():
        names = ", ".join(keys)
        key_sql = ", ".join(f"{expr} AS {name}" for name, expr in keys.items())
        day_sql = ", ".join(f"sum({expr}) AS {name}" for name, expr in values.items())
        total_sql = ", ".join(f"(sum({name}) OVER w)::BIGINT AS {name}" for name in values)
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {table} AS
            WITH daily AS (
                SELECT {key_sql}, end_date AS day, {day_sql} FROM history_balls GROUP BY ALL
            )
            SELECT {names}, day, {total_sql} FROM daily
            WINDOW w AS (PARTITION BY {names} ORDER BY day)
            ORDER BY {names}, day
            """
        )
    # League rates use a rolling window, so these stay as daily (not cumulative) totals.
    con.execute(
        """
        CREATE OR REPLACE TABLE history_league AS
        SELECT end_date AS day, count(*)::BIGINT AS n, sum(runs_total)::BIGINT AS runs,
               sum(team_wicket)::BIGINT AS wkts
        FROM history_balls GROUP BY end_date ORDER BY end_date
        """
    )
    con.execute("CREATE OR REPLACE TABLE history_meta AS SELECT ? AS code_sha256", [code_hash()])
    con.execute("DROP TABLE history_balls")


def check_history(con: duckdb.DuckDBPyConnection) -> None:
    """Refuse to read history that is missing or was built by different code."""
    try:
        found = con.execute("SELECT code_sha256 FROM history_meta").fetchone()
    except duckdb.CatalogException:
        found = None
    if not found or found[0] != code_hash():
        raise RuntimeError(
            "history tables are missing or out of date; rebuild with scripts/cricket_ingest.py"
        )
