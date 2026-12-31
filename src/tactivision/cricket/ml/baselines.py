"""Baselines that update through time, like the model's history features.

For a match they use exactly the matches the model's history features use: those that
ended at least ``EMBARGO_DAYS`` full days before its start date. Two kinds:

- frequency tables by (innings, over, wickets down), over all earlier matches or a
  rolling window;
- the same table adjusted by how the batter, bowler and (for runs) venue have differed
  from the league. Each entity's rate is shrunk towards the 365-day league rate with the
  same prior the model's history features use.

Nothing here is fitted or tuned on the test period.
"""

from __future__ import annotations

import duckdb
import numpy as np

from tactivision.cricket.history import EMBARGO_DAYS
from tactivision.cricket.ml import evaluate as ev
from tactivision.cricket.ml.features import RUN_CLASSES


def rolling_frequency(
    history_X: np.ndarray,
    history_labels: np.ndarray,
    history_day: np.ndarray,
    query_X: np.ndarray,
    query_day: np.ndarray,
    classes: int,
    prior: float,
    *,
    window_days: int | None = None,
) -> list[np.ndarray]:
    """Predictions at each nesting level, from history rows that precede each query row.

    ``history_day`` is the last day of a row's match and ``query_day`` the start date of
    the match predicted. Only rows before ``d - EMBARGO_DAYS`` count, and with
    ``window_days`` only those from ``d - window_days`` on.
    """
    days, day_index = np.unique(history_day, return_inverse=True)
    queries, query_index = np.unique(query_day, return_inverse=True)
    high = np.searchsorted(days, queries - np.timedelta64(EMBARGO_DAYS, "D"), side="left")
    low = (
        np.zeros_like(high)
        if window_days is None
        else np.searchsorted(days, queries - np.timedelta64(window_days, "D"), side="left")
    )
    history_cells, query_cells = ev.cells(history_X), ev.cells(query_X)
    cumulative = []
    for cell, size in history_cells:
        counts = np.zeros((len(days) + 1, size, classes))
        np.add.at(counts, (day_index + 1, cell, history_labels.astype(int)), 1)
        cumulative.append(counts.cumsum(axis=0))

    out = [np.empty((len(query_X), classes)) for _ in history_cells]
    order = np.argsort(query_index, kind="stable")
    bounds = np.searchsorted(query_index[order], np.arange(len(queries) + 1))
    for q in range(len(queries)):
        rows = order[bounds[q] : bounds[q + 1]]
        tables = ev.shrink_tables([c[high[q]] - c[low[q]] for c in cumulative], prior)
        for level, table in enumerate(tables):
            out[level][rows] = table[query_cells[level][0][rows]]
    return out


_LABELS = ["(y_wicket = 1)", "(y_wicket = 0)"] + [
    f"(y_runs_class = {k})" for k in range(RUN_CLASSES)
]
_COLUMNS = ["wicket", "no_wicket"] + [f"runs_{k}" for k in range(RUN_CLASSES)]
_ENTITIES = {"batter": "batter_id", "bowler": "bowler_id", "venue": "venue_key"}


def entity_history(con: duckdb.DuckDBPyConnection, where: str = "eligible") -> dict:
    """Outcome counts known before each delivery, for its batter, bowler, venue and league.

    Reads ``delivery_features`` built over the whole database. Rows come back in the same
    order as :func:`features.fetch` with the same ``where``. Each value is an array of
    shape (rows, 9): wicket, no wicket, then the seven run classes.
    """
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE labelled AS
        SELECT f.match_id, f.innings_no, f.seq, f.start_date, f.eligible,
               f.y_wicket, f.y_runs_class, d.batter_id, d.bowler_id,
               coalesce(m.venue, '') AS venue_key, m.end_date
        FROM delivery_features f
        JOIN deliveries d USING (match_id, innings_no, seq)
        JOIN matches m USING (match_id)
        """
    )
    sums = ", ".join(f"sum({sql}::INT) AS {name}" for sql, name in zip(_LABELS, _COLUMNS))
    totals = ", ".join(f"sum({name}) OVER w AS {name}" for name in _COLUMNS)
    for entity, key in _ENTITIES.items():
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE seen_{entity} AS
            WITH daily AS (
                SELECT {key}, end_date AS day, {sums} FROM labelled GROUP BY ALL
            )
            SELECT {key}, day, {totals} FROM daily
            WINDOW w AS (PARTITION BY {key} ORDER BY day)
            """
        )
    league = ", ".join(f"sum(h.{name}) AS {name}" for name in _COLUMNS)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE seen_league AS
        WITH daily AS (SELECT end_date AS day, {sums} FROM labelled GROUP BY end_date)
        SELECT q.start_date, {league}
        FROM (SELECT DISTINCT start_date FROM labelled) q
        LEFT JOIN daily h ON h.day >= q.start_date - 365 AND h.day < q.start_date - {EMBARGO_DAYS}
        GROUP BY q.start_date
        """
    )

    out = {}
    order = "ORDER BY l.start_date, l.match_id, l.innings_no, l.seq"
    for entity, key in [*_ENTITIES.items(), ("league", None)]:
        selected = ", ".join(f"coalesce(h.{name}, 0) AS {name}" for name in _COLUMNS)
        join = (
            "JOIN seen_league h ON h.start_date = l.start_date"
            if key is None
            else f"ASOF LEFT JOIN seen_{entity} h ON l.{key} = h.{key} AND l.start_date - {EMBARGO_DAYS} > h.day"
        )
        data = con.execute(
            f"SELECT {selected} FROM labelled l {join} WHERE {where} {order}"
        ).fetchnumpy()
        out[entity] = np.column_stack(
            [np.ma.filled(np.ma.asarray(data[n], dtype=np.float64), 0.0) for n in _COLUMNS]
        )
    return out


def adjust(cell: np.ndarray, league: np.ndarray, entities: list[np.ndarray], prior: float
           ) -> np.ndarray:
    """``cell`` probabilities scaled by each entity's rate relative to the league.

    ``league`` and ``entities`` are outcome counts with shape (rows, classes).
    """
    total = league.sum(axis=1, keepdims=True)
    rate = np.divide(league, total, out=cell.copy(), where=total > 0)
    scaled = cell.copy()
    for counts in entities:
        shrunk = (counts + prior * rate) / (counts.sum(axis=1, keepdims=True) + prior)
        scaled *= np.divide(shrunk, rate, out=np.ones_like(rate), where=rate > 0)
    return scaled / scaled.sum(axis=1, keepdims=True)


def player_adjusted(cell: np.ndarray, history: dict, classes: int, prior: float) -> np.ndarray:
    """Adjusted probabilities for the wicket (2 classes) or runs task."""
    if classes == 2:
        # History columns are (wicket, no wicket); probabilities are (no wicket, wicket).
        columns, entities = [1, 0], ("batter", "bowler")
    else:
        columns, entities = list(range(2, 2 + RUN_CLASSES)), ("batter", "bowler", "venue")
    return adjust(
        cell, history["league"][:, columns], [history[e][:, columns] for e in entities], prior
    )
