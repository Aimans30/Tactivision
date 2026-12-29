"""Core statistics, computed from delivery rows with the usual scoring conventions.

- Balls faced exclude wides; no-balls count.
- A bowler concedes batter runs, wides and no-balls, not byes, leg-byes or penalties.
- Run outs, retirements and obstruction are not credited to the bowler.
- ``retired hurt`` and ``retired not out`` are not dismissals.
- Super overs are excluded from career figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import duckdb

NOT_DISMISSALS = "('retired hurt', 'retired not out')"
BOWLER_KINDS = "('bowled', 'caught', 'lbw', 'stumped', 'caught and bowled', 'hit wicket')"
FORMAT_SQL = "CASE WHEN m.balls_per_over = 5 THEN 'Hundred' ELSE m.match_type END"


@dataclass(frozen=True)
class Filters:
    match_type: str | None = None
    team_type: str | None = None
    gender: str | None = None
    date_from: date | None = None
    date_to: date | None = None

    def sql(self) -> tuple[str, list[Any]]:
        clauses, params = ["TRUE"], []
        for clause, value in (
            (f"{FORMAT_SQL} = ?", self.match_type),
            ("m.team_type = ?", self.team_type),
            ("m.gender = ?", self.gender),
            ("m.start_date >= ?", self.date_from),
            ("m.start_date <= ?", self.date_to),
        ):
            if value is not None:
                clauses.append(clause)
                params.append(value)
        return " AND ".join(clauses), params


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None) -> list[dict]:
    cursor = con.execute(sql, params or [])
    names = [c[0] for c in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _ratio(numerator: float, denominator: float, scale: float = 1.0) -> float | None:
    return round(scale * numerator / denominator, 2) if denominator else None


def overs_text(balls: int, balls_per_over: int) -> str:
    whole, rest = divmod(balls, balls_per_over)
    return f"{whole}.{rest}" if rest else str(whole)


def status(con: duckdb.DuckDBPyConnection) -> dict:
    meta = _rows(con, "SELECT ingested_at, source_sha256 FROM ingest_meta")[0]
    totals = _rows(
        con,
        "SELECT count(*) AS matches, min(start_date) AS first_match, "
        "max(start_date) AS last_match FROM matches",
    )[0]
    deliveries = con.execute("SELECT count(*) FROM deliveries").fetchone()[0]
    return {**meta, **totals, "deliveries": deliveries}


def search_players(con: duckdb.DuckDBPyConnection, query: str, limit: int = 20) -> list[dict]:
    """Match on the scorecard name ('V Kohli') or a registered alternative name."""
    escaped = query.strip().replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
    pattern = f"%{escaped}%"
    return _rows(
        con,
        r"""
        WITH hits AS (
            SELECT player_id FROM match_players WHERE player ILIKE ? ESCAPE '\'
            UNION
            SELECT player_id FROM player_names WHERE name ILIKE ? ESCAPE '\'
        )
        SELECT p.player_id,
               arg_max(p.player, m.start_date) AS name,
               count(DISTINCT p.match_id) AS matches,
               list_sort(list(DISTINCT p.team)) AS teams,
               min(m.start_date) AS first_match,
               max(m.start_date) AS last_match
        FROM match_players p JOIN hits USING (player_id) JOIN matches m USING (match_id)
        GROUP BY p.player_id
        ORDER BY matches DESC, name
        LIMIT ?
        """,
        [pattern, pattern, limit],
    )


def player_exists(con: duckdb.DuckDBPyConnection, player_id: str) -> bool:
    return (
        con.execute("SELECT 1 FROM match_players WHERE player_id = ? LIMIT 1", [player_id])
        .fetchone()
        is not None
    )


def batting(con: duckdb.DuckDBPyConnection, player_id: str, filters: Filters) -> list[dict]:
    where, params = filters.sql()
    rows = _rows(
        con,
        f"""
        WITH appeared AS (
            SELECT match_id, innings_no FROM deliveries
            WHERE batter_id = ? OR non_striker_id = ?
            UNION
            SELECT match_id, innings_no FROM wickets WHERE player_out_id = ?
        ),
        faced AS (
            SELECT match_id, innings_no,
                   sum(runs_batter) AS runs,
                   count(*) FILTER (WHERE wides = 0) AS balls,
                   count(*) FILTER (WHERE runs_batter = 4 AND NOT non_boundary) AS fours,
                   count(*) FILTER (WHERE runs_batter = 6 AND NOT non_boundary) AS sixes
            FROM deliveries WHERE batter_id = ? GROUP BY ALL
        ),
        dismissed AS (
            SELECT DISTINCT match_id, innings_no FROM wickets
            WHERE player_out_id = ? AND kind NOT IN {NOT_DISMISSALS}
        ),
        per_innings AS (
            SELECT {FORMAT_SQL} AS format, m.team_type, a.match_id,
                   coalesce(f.runs, 0) AS runs, coalesce(f.balls, 0) AS balls,
                   coalesce(f.fours, 0) AS fours, coalesce(f.sixes, 0) AS sixes,
                   d.match_id IS NOT NULL AS out
            FROM appeared a
            JOIN innings i USING (match_id, innings_no)
            JOIN matches m USING (match_id)
            LEFT JOIN faced f USING (match_id, innings_no)
            LEFT JOIN dismissed d USING (match_id, innings_no)
            WHERE NOT i.super_over AND {where}
        ),
        played AS (
            SELECT {FORMAT_SQL} AS format, m.team_type, count(DISTINCT m.match_id) AS matches
            FROM match_players p JOIN matches m USING (match_id)
            WHERE p.player_id = ? AND {where}
            GROUP BY ALL
        )
        SELECT format, team_type, any_value(matches) AS matches,
               count(*) AS innings,
               count(*) FILTER (WHERE NOT out) AS not_outs,
               sum(runs) AS runs, sum(balls) AS balls,
               sum(fours) AS fours, sum(sixes) AS sixes,
               max(runs) AS highest,
               max(runs * 2 + (NOT out)::INT) % 2 = 1 AS highest_not_out,
               count(*) FILTER (WHERE runs >= 50 AND runs < 100) AS fifties,
               count(*) FILTER (WHERE runs >= 100) AS hundreds
        FROM per_innings JOIN played USING (format, team_type)
        GROUP BY format, team_type
        ORDER BY runs DESC, format
        """,
        [player_id] * 5 + params + [player_id] + params,
    )
    for row in rows:
        row["average"] = _ratio(row["runs"], row["innings"] - row["not_outs"])
        row["strike_rate"] = _ratio(row["runs"], row["balls"], 100)
    return rows


def _bowling_overs(where: str) -> str:
    """One row per (match, innings, over, bowler) with the bowler's figures in it."""
    return f"""
        SELECT d.match_id, d.innings_no, d.over_no, d.bowler_id,
               arg_min(d.bowler, d.seq) AS bowler,
               min(d.seq) AS first_seq,
               count(*) FILTER (WHERE d.wides = 0 AND d.noballs = 0) AS balls,
               sum(d.runs_batter + d.wides + d.noballs) AS runs,
               sum(d.wides) AS wides, sum(d.noballs) AS noballs,
               count(w.seq) AS wickets
        FROM deliveries d
        LEFT JOIN (
            SELECT match_id, innings_no, seq FROM wickets WHERE kind IN {BOWLER_KINDS}
        ) w USING (match_id, innings_no, seq)
        WHERE {where}
        GROUP BY d.match_id, d.innings_no, d.over_no, d.bowler_id
    """


def bowling(con: duckdb.DuckDBPyConnection, player_id: str, filters: Filters) -> list[dict]:
    where, params = filters.sql()
    overs = _bowling_overs("d.bowler_id = ?")
    rows = _rows(
        con,
        f"""
        WITH overs AS ({overs}),
        per_innings AS (
            SELECT {FORMAT_SQL} AS format, m.team_type, o.match_id, o.innings_no,
                   sum(o.balls) AS balls, sum(o.runs) AS runs, sum(o.wickets) AS wickets,
                   count(*) FILTER (WHERE o.balls >= m.balls_per_over AND o.runs = 0) AS maidens
            FROM overs o
            JOIN innings i USING (match_id, innings_no)
            JOIN matches m USING (match_id)
            WHERE NOT i.super_over AND {where}
            GROUP BY ALL
        ),
        played AS (
            SELECT {FORMAT_SQL} AS format, m.team_type, count(DISTINCT m.match_id) AS matches
            FROM match_players p JOIN matches m USING (match_id)
            WHERE p.player_id = ? AND {where}
            GROUP BY ALL
        )
        SELECT format, team_type, any_value(matches) AS matches, count(*) AS innings,
               sum(balls) AS balls, sum(maidens) AS maidens, sum(runs) AS runs,
               sum(wickets) AS wickets,
               arg_max(wickets::VARCHAR || '/' || runs::VARCHAR, wickets * 100000 - runs) AS best,
               count(*) FILTER (WHERE wickets >= 5) AS five_wickets
        FROM per_innings JOIN played USING (format, team_type)
        GROUP BY format, team_type
        ORDER BY wickets DESC, format
        """,
        [player_id] + params + [player_id] + params,
    )
    for row in rows:
        # Economy is per six balls so The Hundred's five-ball overs stay comparable.
        row["average"] = _ratio(row["runs"], row["wickets"])
        row["economy"] = _ratio(row["runs"], row["balls"], 6)
        row["strike_rate"] = _ratio(row["balls"], row["wickets"])
    return rows


def result_text(match: dict) -> str:
    winner, method = match.get("winner"), match.get("method")
    suffix = f" ({method})" if method else ""
    if winner:
        if match.get("by_innings"):
            runs = match.get("by_runs")
            tail = f" and {runs} run{'s' if runs != 1 else ''}" if runs else ""
            return f"{winner} won by an innings{tail}{suffix}"
        for key, unit in (("by_runs", "run"), ("by_wickets", "wicket")):
            value = match.get(key)
            if value:
                return f"{winner} won by {value} {unit}{'s' if value != 1 else ''}{suffix}"
        return f"{winner} won{suffix}"
    text = (match.get("result") or "no result").capitalize()
    if match.get("tiebreak_winner"):
        text += f" ({match['tiebreak_winner']} won the tie-break)"
    return text + suffix


def _summary(match: dict) -> dict:
    return {**match, "result_text": result_text(match)}


def list_matches(
    con: duckdb.DuckDBPyConnection,
    filters: Filters,
    *,
    team: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    where, params = filters.sql()
    if team:
        where += " AND (m.team1 ILIKE ? OR m.team2 ILIKE ?)"
        params += [f"%{team.strip()}%"] * 2
    rows = _rows(
        con,
        f"SELECT m.*, {FORMAT_SQL} AS format FROM matches m WHERE {where} "
        "ORDER BY m.start_date DESC, m.match_id DESC LIMIT ? OFFSET ?",
        params + [limit, offset],
    )
    return [_summary(row) for row in rows]


def _dismissal_text(wicket: dict | None, bowler: str | None) -> str:
    if wicket is None:
        return "not out"
    kind, fielders = wicket["kind"], wicket["fielders"]
    if kind == "bowled":
        return f"b {bowler}"
    if kind == "lbw":
        return f"lbw b {bowler}"
    if kind == "caught":
        return f"c {fielders or '?'} b {bowler}"
    if kind == "caught and bowled":
        return f"c & b {bowler}"
    if kind == "stumped":
        return f"st {fielders or '?'} b {bowler}"
    if kind == "hit wicket":
        return f"hit wicket b {bowler}"
    return f"{kind} ({fielders})" if fielders else kind


def scorecard(con: duckdb.DuckDBPyConnection, match_id: str) -> dict | None:
    found = _rows(
        con,
        f"SELECT m.*, {FORMAT_SQL} AS format FROM matches m WHERE match_id = ?",
        [match_id],
    )
    if not found:
        return None
    match = found[0]
    bpo = match["balls_per_over"]
    innings_rows = _rows(
        con, "SELECT * FROM innings WHERE match_id = ? ORDER BY innings_no", [match_id]
    )
    deliveries = _rows(
        con, "SELECT * FROM deliveries WHERE match_id = ? ORDER BY innings_no, seq", [match_id]
    )
    wickets = _rows(
        con, "SELECT * FROM wickets WHERE match_id = ? ORDER BY innings_no, seq", [match_id]
    )
    bowling_rows = _rows(con, _bowling_overs("d.match_id = ?") + " ORDER BY first_seq", [match_id])

    cards = []
    for innings in innings_rows:
        number = innings["innings_no"]
        balls = [d for d in deliveries if d["innings_no"] == number]
        fallen = [w for w in wickets if w["innings_no"] == number]
        by_seq = {d["seq"]: d for d in balls}

        batters: dict[str, dict] = {}

        def batter(player_id: str, name: str) -> dict:
            return batters.setdefault(
                player_id,
                {"name": name, "player_id": player_id, "dismissal": "not out",
                 "runs": 0, "balls": 0, "fours": 0, "sixes": 0},
            )

        for d in balls:
            striker = batter(d["batter_id"], d["batter"])
            batter(d["non_striker_id"], d["non_striker"])
            striker["runs"] += d["runs_batter"]
            striker["balls"] += d["wides"] == 0
            striker["fours"] += d["runs_batter"] == 4 and not d["non_boundary"]
            striker["sixes"] += d["runs_batter"] == 6 and not d["non_boundary"]
        for w in fallen:
            entry = batter(w["player_out_id"], w["player_out"])
            entry["dismissal"] = _dismissal_text(w, by_seq[w["seq"]]["bowler"])
        for entry in batters.values():
            entry["strike_rate"] = _ratio(entry["runs"], entry["balls"], 100)

        bowlers: dict[str, dict] = {}
        for over in (o for o in bowling_rows if o["innings_no"] == number):
            entry = bowlers.setdefault(
                over["bowler_id"],
                {"name": over["bowler"], "player_id": over["bowler_id"], "balls": 0,
                 "maidens": 0, "runs": 0, "wickets": 0, "wides": 0, "noballs": 0},
            )
            for key in ("balls", "runs", "wickets", "wides", "noballs"):
                entry[key] += over[key]
            entry["maidens"] += over["balls"] >= bpo and over["runs"] == 0
        for entry in bowlers.values():
            count = entry.pop("balls")
            entry["overs"] = overs_text(count, bpo)
            entry["economy"] = _ratio(entry["runs"], count, 6)

        penalty = innings["penalty_runs_pre"] + innings["penalty_runs_post"]
        extras = {
            key: sum(d[key] for d in balls) for key in ("wides", "noballs", "byes", "legbyes")
        }
        extras["penalty"] = penalty + sum(d["penalty"] for d in balls)
        extras["total"] = sum(extras.values())

        # Every over before the last is complete, even if the umpire miscounted it.
        overs = "0"
        if balls:
            last = balls[-1]["over_no"]
            legal = sum(
                1 for d in balls if d["over_no"] == last and d["wides"] == 0 and d["noballs"] == 0
            )
            overs = str(last + 1) if legal >= bpo else (f"{last}.{legal}" if legal else str(last))

        cards.append(
            {
                "innings_no": number,
                "batting_team": innings["batting_team"],
                "super_over": innings["super_over"],
                "declared": innings["declared"],
                "runs": sum(d["runs_total"] for d in balls) + penalty,
                "wickets": sum(
                    w["kind"] not in ("retired hurt", "retired not out") for w in fallen
                ),
                "overs": overs,
                "extras": extras,
                "batting": list(batters.values()),
                "bowling": list(bowlers.values()),
            }
        )
    return {
        "match": _summary(match),
        "innings": cards,
    }
