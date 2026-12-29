"""Pre-delivery features.

Every feature for a delivery uses only:
- deliveries earlier in the same match (window frames end at ``1 PRECEDING``),
- who is about to bat and bowl, and fixed match facts, and
- matches that started on an earlier date (never the same day).

The delivery's own runs, extras and wickets appear only in the ``y_*`` label columns.
"""

from __future__ import annotations

import duckdb
import numpy as np

FEATURE_VERSION = "1"

# Runs classes: 0, 1, 2, 3, 4, 5, and 6 or more.
RUN_CLASSES = 7

FEATURES = [
    "innings_no", "over_no", "legal_in_over", "deliveries_in_over", "legal_bowled",
    "balls_remaining", "is_international", "score", "wickets_down", "run_rate", "target",
    "runs_required", "required_rate", "runs_last6", "runs_last12", "wickets_last12",
    "boundaries_last12", "dots_last12", "previous_was_noball", "batter_runs", "batter_balls",
    "partnership_runs", "partnership_balls", "bowler_balls", "bowler_runs", "bowler_wickets",
    "batter_hist_balls", "batter_hist_rpb", "batter_hist_out_rate", "batter_hist_boundary_rate",
    "bowler_hist_balls", "bowler_hist_rpb", "bowler_hist_wkt_rate", "venue_hist_balls",
    "venue_hist_rpb", "recent_rpb", "recent_wkt_rate",
]

_NOT_TEAM_WICKET = "('retired hurt', 'retired not out', 'retired out', 'timed out')"
_BOWLER_KINDS = "('bowled', 'caught', 'lbw', 'stumped', 'caught and bowled', 'hit wicket')"
# Used only before there is any earlier match to estimate a rate from.
_DEFAULT_RPB, _DEFAULT_WKT = 1.25, 0.05


def _sql(deliveries: str, wickets: str, prior: float) -> str:
    before = "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
    earlier = "ORDER BY start_date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
    return f"""
    CREATE OR REPLACE TEMP TABLE delivery_features AS
    WITH pop AS (
        SELECT * FROM matches
        WHERE gender = 'male' AND match_type IN ('T20', 'IT20') AND balls_per_over = 6
    ),
    eligible AS (
        SELECT m.match_id,
               m.method IS NULL
               AND m.result IS DISTINCT FROM 'no result'
               AND coalesce(m.scheduled_overs, 20) = 20
               AND coalesce(bool_and(coalesce(i.target_overs, 20) = 20), TRUE) AS eligible
        FROM pop m LEFT JOIN innings i ON i.match_id = m.match_id AND NOT i.super_over
        GROUP BY m.match_id, m.method, m.result, m.scheduled_overs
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
    first_innings AS (
        SELECT d.match_id, sum(d.runs_total) + any_value(i.penalty_runs_pre) AS total
        FROM {deliveries} d JOIN innings i USING (match_id, innings_no)
        WHERE d.innings_no = 1 GROUP BY d.match_id
    ),
    balls AS (
        SELECT d.*, m.start_date, m.venue, m.team_type, i.penalty_runs_pre, i.target_runs,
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
    ),
    state AS (
        SELECT *,
            penalty_runs_pre + coalesce(sum(runs_total) OVER inn, 0) AS score,
            coalesce(sum(legal) OVER inn, 0) AS legal_bowled,
            coalesce(sum(state_wicket) OVER inn, 0) AS wickets_down,
            coalesce(sum(legal) OVER ovr, 0) AS legal_in_over,
            count(*) OVER ovr AS deliveries_in_over,
            coalesce(sum(runs_total) OVER last6, 0) AS runs_last6,
            coalesce(sum(runs_total) OVER last12, 0) AS runs_last12,
            coalesce(sum(team_wicket) OVER last12, 0) AS wickets_last12,
            coalesce(sum(boundary) OVER last12, 0) AS boundaries_last12,
            coalesce(sum((runs_total = 0)::INT) OVER last12, 0) AS dots_last12,
            coalesce(lag(noballs) OVER ordered > 0, FALSE)::INT AS previous_was_noball,
            coalesce(sum(runs_batter) OVER bat, 0) AS batter_runs,
            coalesce(sum((wides = 0)::INT) OVER bat, 0) AS batter_balls,
            coalesce(sum(legal) OVER bowl, 0) AS bowler_balls,
            coalesce(sum(runs_batter + wides + noballs) OVER bowl, 0) AS bowler_runs,
            coalesce(sum(bowler_wicket) OVER bowl, 0) AS bowler_wickets
        FROM balls
        WINDOW
            ordered AS (PARTITION BY match_id, innings_no ORDER BY seq),
            inn AS (PARTITION BY match_id, innings_no ORDER BY seq {before}),
            ovr AS (PARTITION BY match_id, innings_no, over_no ORDER BY seq {before}),
            last6 AS (PARTITION BY match_id, innings_no ORDER BY seq
                      ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING),
            last12 AS (PARTITION BY match_id, innings_no ORDER BY seq
                       ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING),
            bat AS (PARTITION BY match_id, innings_no, batter_id ORDER BY seq {before}),
            bowl AS (PARTITION BY match_id, innings_no, bowler_id ORDER BY seq {before})
    ),
    partnered AS (
        SELECT *,
            coalesce(sum(runs_total) OVER stand, 0) AS partnership_runs,
            coalesce(sum(legal) OVER stand, 0) AS partnership_balls
        FROM state
        WINDOW stand AS (PARTITION BY match_id, innings_no, wickets_down ORDER BY seq {before})
    ),
    league_day AS (
        SELECT start_date, count(*) AS n, sum(runs_total) AS runs, sum(team_wicket) AS wkts
        FROM balls GROUP BY start_date
    ),
    league AS (
        SELECT start_date,
               coalesce(sum(runs) OVER year / sum(n) OVER year, {_DEFAULT_RPB}) AS recent_rpb,
               coalesce(sum(wkts) OVER year / sum(n) OVER year, {_DEFAULT_WKT}) AS recent_wkt_rate
        FROM league_day
        WINDOW year AS (ORDER BY start_date
                        RANGE BETWEEN INTERVAL 365 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING)
    ),
    batter_day AS (
        SELECT batter_id, start_date, sum((wides = 0)::INT) AS n, sum(runs_batter) AS runs,
               sum(striker_out) AS outs, sum(boundary) AS boundaries
        FROM balls GROUP BY ALL
    ),
    batter_hist AS (
        SELECT batter_id, start_date,
               coalesce(sum(n) OVER w, 0) AS n, coalesce(sum(runs) OVER w, 0) AS runs,
               coalesce(sum(outs) OVER w, 0) AS outs,
               coalesce(sum(boundaries) OVER w, 0) AS boundaries
        FROM batter_day WINDOW w AS (PARTITION BY batter_id {earlier})
    ),
    bowler_day AS (
        SELECT bowler_id, start_date, sum(legal) AS n,
               sum(runs_batter + wides + noballs) AS runs, sum(bowler_wicket) AS wkts
        FROM balls GROUP BY ALL
    ),
    bowler_hist AS (
        SELECT bowler_id, start_date,
               coalesce(sum(n) OVER w, 0) AS n, coalesce(sum(runs) OVER w, 0) AS runs,
               coalesce(sum(wkts) OVER w, 0) AS wkts
        FROM bowler_day WINDOW w AS (PARTITION BY bowler_id {earlier})
    ),
    venue_day AS (
        SELECT venue, start_date, count(*) AS n, sum(runs_total) AS runs
        FROM balls GROUP BY ALL
    ),
    venue_hist AS (
        SELECT venue, start_date,
               coalesce(sum(n) OVER w, 0) AS n, coalesce(sum(runs) OVER w, 0) AS runs
        FROM venue_day WINDOW w AS (PARTITION BY venue {earlier})
    ),
    joined AS (
        SELECT p.*, l.recent_rpb, l.recent_wkt_rate,
               bh.n AS bat_n, bh.runs AS bat_hist_runs, bh.outs AS bat_hist_outs,
               bh.boundaries AS bat_hist_boundaries,
               wh.n AS bowl_n, wh.runs AS bowl_hist_runs, wh.wkts AS bowl_hist_wkts,
               vh.n AS venue_n, vh.runs AS venue_runs,
               CASE WHEN p.innings_no = 2
                    THEN coalesce(p.target_runs, f.total + 1) END AS target
        FROM partnered p
        JOIN league l USING (start_date)
        JOIN batter_hist bh USING (batter_id, start_date)
        JOIN bowler_hist wh USING (bowler_id, start_date)
        LEFT JOIN venue_hist vh
               ON vh.venue IS NOT DISTINCT FROM p.venue AND vh.start_date = p.start_date
        LEFT JOIN first_innings f USING (match_id)
    )
    SELECT
        j.match_id, j.start_date, j.innings_no, j.seq, e.eligible,
        j.team_wicket AS y_wicket,
        least(j.runs_total, {RUN_CLASSES - 1}) AS y_runs_class,
        j.runs_total AS y_runs,
        j.over_no, j.legal_in_over, j.deliveries_in_over, j.legal_bowled,
        greatest(120 - j.legal_bowled, 0) AS balls_remaining,
        (j.team_type = 'international')::INT AS is_international,
        j.score, j.wickets_down,
        CASE WHEN j.legal_bowled > 0 THEN 6.0 * j.score / j.legal_bowled END AS run_rate,
        j.target,
        j.target - j.score AS runs_required,
        6.0 * (j.target - j.score) / greatest(120 - j.legal_bowled, 1) AS required_rate,
        j.runs_last6, j.runs_last12, j.wickets_last12, j.boundaries_last12, j.dots_last12,
        j.previous_was_noball, j.batter_runs, j.batter_balls,
        j.partnership_runs, j.partnership_balls,
        j.bowler_balls, j.bowler_runs, j.bowler_wickets,
        j.bat_n AS batter_hist_balls,
        (j.bat_hist_runs + {prior} * j.recent_rpb) / (j.bat_n + {prior}) AS batter_hist_rpb,
        (j.bat_hist_outs + {prior} * j.recent_wkt_rate) / (j.bat_n + {prior})
            AS batter_hist_out_rate,
        (j.bat_hist_boundaries + {prior} * 0.16) / (j.bat_n + {prior})
            AS batter_hist_boundary_rate,
        j.bowl_n AS bowler_hist_balls,
        (j.bowl_hist_runs + {prior} * j.recent_rpb) / (j.bowl_n + {prior}) AS bowler_hist_rpb,
        (j.bowl_hist_wkts + {prior} * j.recent_wkt_rate) / (j.bowl_n + {prior})
            AS bowler_hist_wkt_rate,
        coalesce(j.venue_n, 0) AS venue_hist_balls,
        (coalesce(j.venue_runs, 0) + {prior} * j.recent_rpb) / (coalesce(j.venue_n, 0) + {prior})
            AS venue_hist_rpb,
        j.recent_rpb, j.recent_wkt_rate
    FROM joined j JOIN eligible e USING (match_id)
    """


def build_features(
    con: duckdb.DuckDBPyConnection,
    *,
    prior_balls: float,
    deliveries: str = "deliveries",
    wickets: str = "wickets",
) -> None:
    """Create the temp table ``delivery_features`` from the named source relations."""
    con.execute(_sql(deliveries, wickets, float(prior_balls)))


def fetch(con: duckdb.DuckDBPyConnection, where: str = "TRUE", params: list | None = None) -> dict:
    """Rows of ``delivery_features`` as numpy arrays, in a stable order.

    Returns ``X`` (float32, NaN where a feature does not apply), labels and keys.
    """
    columns = ["match_id", "start_date", "innings_no", "seq", "y_wicket", "y_runs_class", "y_runs"]
    selected = columns + [f for f in FEATURES if f not in columns]
    data = con.execute(
        f"SELECT {', '.join(selected)} FROM delivery_features WHERE {where} "
        "ORDER BY start_date, match_id, innings_no, seq",
        params or [],
    ).fetchnumpy()
    rows = len(data["match_id"])
    matrix = np.empty((rows, len(FEATURES)), dtype=np.float32)
    for index, name in enumerate(FEATURES):
        matrix[:, index] = np.ma.filled(np.ma.asarray(data[name], dtype=np.float32), np.nan)
    return {
        "X": matrix,
        "match_id": np.asarray(data["match_id"]),
        "start_date": np.asarray(data["start_date"]).astype("datetime64[D]"),
        "innings_no": np.asarray(data["innings_no"], dtype=np.int16),
        "seq": np.asarray(data["seq"], dtype=np.int32),
        "y_wicket": np.asarray(data["y_wicket"], dtype=np.int8),
        "y_runs_class": np.asarray(data["y_runs_class"], dtype=np.int8),
        "y_runs": np.asarray(data["y_runs"], dtype=np.float32),
    }
