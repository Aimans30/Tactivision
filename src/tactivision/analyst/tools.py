"""The only things the model can do: a fixed set of read-only queries.

Arguments are validated here; the model never supplies SQL or a path. Each tool returns
``data`` plus where it came from, how much it rests on, and what it cannot tell you.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from functools import lru_cache
from typing import Annotated, Any, Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tactivision.cricket import ATTRIBUTION, SCHEMA_VERSION, stats
from tactivision.cricket.config import PROJECT_ROOT, db_path
from tactivision.video_analysis.jobs import JobStore

SMALL_SAMPLE_BALLS = 120
MAX_TIMELINE_SEGMENTS = 60
TOP_CONTRIBUTIONS = 6
CRICSHEET = f"Cricsheet ball-by-ball database. {ATTRIBUTION}"
COVERAGE = "Covers only matches present in Cricsheet, so it can differ from official records."


class ToolError(Exception):
    """A problem the model is told about, so it can correct itself or say so."""


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


PlayerId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")]
MatchId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")]


class _Filtered(_Args):
    match_type: Literal["Test", "ODI", "T20", "IT20", "ODM", "MDM", "Hundred"] | None = None
    team_type: Literal["international", "club"] | None = None
    gender: Literal["male", "female"] | None = None
    date_from: date | None = None
    date_to: date | None = None

    def filters(self) -> stats.Filters:
        return stats.Filters(self.match_type, self.team_type, self.gender,
                             self.date_from, self.date_to)


class SearchPlayers(_Args):
    name: str = Field(min_length=2, max_length=60)


class PlayerStatistics(_Filtered):
    player_id: PlayerId


class ComparePlayers(_Filtered):
    player_ids: list[PlayerId] = Field(min_length=2, max_length=4)


class FindMatches(_Filtered):
    team: str | None = Field(None, min_length=2, max_length=60)
    opponent: str | None = Field(None, min_length=2, max_length=60)


class MatchScorecard(_Args):
    match_id: MatchId


class ExplainDelivery(_Args):
    match_id: MatchId
    innings: int = Field(ge=1, le=2)
    over: int = Field(ge=1, le=20)
    ball: int = Field(ge=1, le=20)
    runs_class: int | None = Field(None, ge=0, le=6)


class ListVideos(_Args):
    pass


class VideoAnalysis(_Args):
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")


def _result(data: Any, source: str, sample: Any, limitations: list[str]) -> dict:
    return {"data": data, "source": source, "sample_size": sample, "limitations": limitations}


def _database() -> duckdb.DuckDBPyConnection:
    path = db_path()
    if not path.is_file():
        raise ToolError("The cricket database has not been built on this server.")
    try:
        con = duckdb.connect(str(path), read_only=True)
        version = con.execute("SELECT schema_version FROM ingest_meta").fetchone()[0]
    except duckdb.Error:
        raise ToolError("The cricket database cannot be read.") from None
    if version != SCHEMA_VERSION:
        con.close()
        raise ToolError("The cricket database is from another schema version.")
    return con


# ---------- statistics ----------

def search_players(args: SearchPlayers) -> dict:
    with _database() as con:
        hits = stats.search_players(con, args.name, 10)
    return _result(hits, CRICSHEET, f"{len(hits)} players matched (at most 10 returned)", [
        COVERAGE, "Scorecards use initials; if several players match, ask which one is meant."
    ])


def _player(con: duckdb.DuckDBPyConnection, player_id: str, filters: stats.Filters) -> dict:
    name = con.execute(
        "SELECT arg_max(p.player, m.start_date) FROM match_players p "
        "JOIN matches m USING (match_id) WHERE p.player_id = ?", [player_id]
    ).fetchone()[0]
    if name is None:
        raise ToolError(f"Unknown player_id {player_id}. Use search_players first.")
    return {"player_id": player_id, "name": name,
            "batting": stats.batting(con, player_id, filters),
            "bowling": stats.bowling(con, player_id, filters)}


def _player_sample(player: dict) -> str:
    parts = []
    for kind, unit in (("batting", "faced"), ("bowling", "bowled")):
        balls = sum(row["balls"] for row in player[kind])
        innings = sum(row["innings"] for row in player[kind])
        note = " (small sample)" if 0 < balls < SMALL_SAMPLE_BALLS else ""
        parts.append(f"{kind}: {innings} innings, {balls} balls {unit}{note}")
    return f"{player['name']}: " + "; ".join(parts)


STAT_LIMITS = [
    COVERAGE,
    "Figures are per format and team type; do not merge or compare across them as if equal.",
    "Raw career aggregates: not adjusted for opposition, venue or era, with no confidence "
    f"intervals. Rows with under {SMALL_SAMPLE_BALLS} balls are unreliable.",
]


def player_statistics(args: PlayerStatistics) -> dict:
    with _database() as con:
        player = _player(con, args.player_id, args.filters())
    return _result(player, CRICSHEET, _player_sample(player), STAT_LIMITS)


def compare_players(args: ComparePlayers) -> dict:
    with _database() as con:
        players = [_player(con, p, args.filters()) for p in args.player_ids]
    return _result(players, CRICSHEET, [_player_sample(p) for p in players], STAT_LIMITS)


def find_matches(args: FindMatches) -> dict:
    where, params = args.filters().sql()
    for name in (args.team, args.opponent):
        if name:
            where += " AND (m.team1 ILIKE ? OR m.team2 ILIKE ?)"
            params += [f"%{name}%"] * 2
    with _database() as con:
        rows = stats._rows(
            con,
            f"SELECT m.*, {stats.FORMAT_SQL} AS format FROM matches m WHERE {where} "
            "ORDER BY m.start_date DESC, m.match_id DESC LIMIT 10", params,
        )
    keys = ("match_id", "start_date", "format", "team_type", "gender", "team1", "team2",
            "venue", "event_name")
    found = [{**{k: r[k] for k in keys}, "result_text": stats.result_text(r)} for r in rows]
    return _result(found, CRICSHEET, f"{len(found)} most recent matching matches (at most 10)",
                   [COVERAGE])


def match_scorecard(args: MatchScorecard) -> dict:
    with _database() as con:
        card = stats.scorecard(con, args.match_id)
    if card is None:
        raise ToolError("Unknown match_id. Use find_matches first.")
    for innings in card["innings"]:
        for row in innings["batting"] + innings["bowling"]:
            row.pop("player_id", None)
    return _result(card, f"{CRICSHEET} Match {args.match_id}.", "1 match", [COVERAGE])


# ---------- delivery predictions ----------

def model_dir():
    root = PROJECT_ROOT / "data" / "cricket" / "models"
    try:
        run_id = (root / "latest.txt").read_text(encoding="utf-8").strip()
    except OSError:
        raise ToolError("No trained delivery model is present on this server.") from None
    return root / run_id


@lru_cache(maxsize=1)
def _predictor(folder: str):
    try:
        from tactivision.cricket.ml.predict import Predictor

        return Predictor(folder)
    except ImportError:
        raise ToolError("The model libraries (the 'ml' extra) are not installed.") from None
    except (OSError, ValueError, KeyError):
        raise ToolError("The delivery model cannot be loaded; retrain it.") from None


def _split(start: date) -> str:
    split = json.loads((PROJECT_ROOT / "configs" / "cricket_delivery_v1.json")
                       .read_text(encoding="utf-8"))["split"]
    if start >= date.fromisoformat(split["calibrate_end"]):
        return "held out: this match was not used to fit the model"
    return "in-sample: this match's period was used to fit, tune or calibrate the model"


def _contributions(row, values) -> list[dict]:
    """The features that moved the raw score most, from one ``pred_contrib`` row."""
    from tactivision.cricket.ml.features import FEATURES

    order = sorted(range(len(FEATURES)), key=lambda i: -abs(values[i]))[:TOP_CONTRIBUTIONS]
    return [
        {"feature": FEATURES[i],
         "value": None if row[i] != row[i] else round(float(row[i]), 3),
         "shap": round(float(values[i]), 4),
         "direction": "raises" if values[i] > 0 else "lowers"}
        for i in order
    ]


def explain_delivery(args: ExplainDelivery) -> dict:
    predictor = _predictor(str(model_dir()))
    with _database() as con:
        balls = con.execute(
            "SELECT seq, batter, bowler, runs_total, wides, noballs, m.start_date "
            "FROM deliveries d JOIN matches m USING (match_id) "
            "WHERE d.match_id = ? AND d.innings_no = ? AND d.over_no = ? ORDER BY seq",
            [args.match_id, args.innings, args.over - 1],
        ).fetchall()
        if args.ball > len(balls):
            raise ToolError(f"No such delivery: that over has {len(balls)} recorded deliveries.")
        seq, batter, bowler, runs, wides, noballs, start = balls[args.ball - 1]
        wicket = con.execute(
            "SELECT string_agg(kind, ', ') FROM wickets "
            "WHERE match_id = ? AND innings_no = ? AND seq = ?",
            [args.match_id, args.innings, seq],
        ).fetchone()[0]
        try:
            row = predictor.features_before(con, args.match_id, args.innings, seq)
        except LookupError:
            raise ToolError("The model only covers men's T20 matches; this one is not.") from None
        except (RuntimeError, duckdb.Error):
            raise ToolError("Model history tables are missing or out of date.") from None

    X = row["X"]
    out = predictor.predict_matrix(X)
    probabilities = [float(p) for p in out["runs_probabilities"][0]]
    chosen = args.runs_class
    if chosen is None:
        chosen = max(range(len(probabilities)), key=probabilities.__getitem__)
    label = lambda k: "6 or more" if k == len(probabilities) - 1 else str(k)  # noqa: E731
    wicket_shap = predictor.boosters["wicket"].predict(X, pred_contrib=True)[0]
    runs_shap = predictor.boosters["runs"].predict(X, pred_contrib=True)[0]
    width = X.shape[1] + 1  # features plus the base value, once per class
    data = {
        "delivery": {"match_id": args.match_id, "innings": args.innings, "over": args.over,
                     "ball_in_over": args.ball, "batter": batter, "bowler": bowler},
        "wicket_probability": round(float(out["wicket_probability"][0]), 4),
        "expected_runs": round(float(out["expected_runs"][0]), 3),
        "runs_probabilities": {label(k): round(p, 4) for k, p in enumerate(probabilities)},
        "explanation": {
            "method": "Exact TreeSHAP from LightGBM, on the model's raw score before "
                      "calibration. Values are not probability points and do not sum to the "
                      "probabilities shown.",
            "wicket": _contributions(X[0], wicket_shap),
            "runs_class_explained": label(chosen),
            "runs": _contributions(X[0], runs_shap[chosen * width:(chosen + 1) * width]),
        },
        "actual_outcome_not_seen_by_model": {
            "runs_including_extras": runs, "wides": wides, "noballs": noballs,
            "wicket": wicket or "none",
        },
        "evaluation_split": _split(start),
    }
    return _result(data, f"Model {predictor.bundle['run_id']} on {CRICSHEET}", "1 delivery", [
        "The model is only slightly better than a simple player-adjusted baseline (test wicket "
        "ROC AUC 0.619). Treat probabilities as weak evidence.",
        "It knows nothing about the pitch, field, delivery type or weather.",
        "A contribution shows what the model used, not what caused the outcome.",
        "Over and ball count every recorded delivery, including wides and no-balls.",
    ])


# ---------- video ----------

VIDEO_LIMITS = [
    "The system does not recognise shot types or assess batting technique.",
    "Identity is not verified: players in similar clothing cannot be told apart.",
    "Tracking, pose and movement labels have not been evaluated against labelled video; the "
    "movement thresholds are hand-chosen.",
    "Nothing is known about the player after tracking is lost.",
]


def _day(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def list_video_analyses(args: ListVideos) -> dict:
    # File names are left out: they may hold personal details.
    jobs = [
        {"job_id": j["job_id"], "uploaded": _day(j["created_at"]), "status": j["status"],
         "duration_seconds": j["video"].get("duration_seconds")}
        for j in JobStore().list(10)
    ]
    return _result(jobs, "TactiVision video job queue, newest first", f"{len(jobs)} jobs",
                   VIDEO_LIMITS)


def video_analysis(args: VideoAnalysis) -> dict:
    store = JobStore()
    try:
        job = store.get(args.job_id)
    except KeyError:
        raise ToolError("Unknown job_id. Use list_video_analyses first.") from None
    source = f"TactiVision video analysis job {args.job_id}"
    if job["status"] != "succeeded":
        data = {"status": job["status"], "error": job["error"]}
        return _result(data, source, "no results", VIDEO_LIMITS)
    folder = store.attempt_dir(args.job_id, job["attempt"])
    try:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        timeline = json.loads((folder / "timeline.json").read_text(encoding="utf-8"))
        data = {
            "video": summary["video"],
            "tracking": summary["tracking"],
            "pose": summary["pose"],
            "selected_at_seconds": summary["selection"]["t"],
            "timeline": timeline[:MAX_TIMELINE_SEGMENTS],
            "timeline_segments_omitted": max(0, len(timeline) - MAX_TIMELINE_SEGMENTS),
        }
    except (OSError, ValueError, KeyError, TypeError):
        raise ToolError("The results of this job cannot be read.") from None
    sample = f"{data['pose'].get('frames_estimated')} frames with a pose estimate, 1 video"
    return _result(data, source, sample, VIDEO_LIMITS)


TOOLS: dict[str, tuple] = {
    "search_players": (SearchPlayers, search_players),
    "player_statistics": (PlayerStatistics, player_statistics),
    "compare_players": (ComparePlayers, compare_players),
    "find_matches": (FindMatches, find_matches),
    "match_scorecard": (MatchScorecard, match_scorecard),
    "explain_delivery": (ExplainDelivery, explain_delivery),
    "list_video_analyses": (ListVideos, list_video_analyses),
    "video_analysis": (VideoAnalysis, video_analysis),
}


def _declare(
    name: str, description: str, required: list[str], /, **properties
) -> dict:
    out: dict = {"name": name, "description": description}
    if properties:
        out["parameters"] = {"type": "object", "properties": properties, "required": required}
    return out


_TEXT = {"type": "string"}
_INT = {"type": "integer"}
_FILTERS = {
    "match_type": {"type": "string",
                   "enum": ["Test", "ODI", "T20", "IT20", "ODM", "MDM", "Hundred"],
                   "description": "Official T20 internationals are T20 with team_type "
                                  "international. IT20 means unofficial ones."},
    "team_type": {"type": "string", "enum": ["international", "club"]},
    "gender": {"type": "string", "enum": ["male", "female"]},
    "date_from": {"type": "string", "description": "YYYY-MM-DD"},
    "date_to": {"type": "string", "description": "YYYY-MM-DD"},
}

DECLARATIONS = [
    _declare("search_players", "Find a player's id by name, e.g. 'V Kohli' or a surname.",
             ["name"], name=_TEXT),
    _declare("player_statistics", "Batting and bowling figures of one player.",
             ["player_id"], player_id=_TEXT, **_FILTERS),
    _declare("compare_players", "Figures of 2 to 4 players under the same filters.",
             ["player_ids"], player_ids={"type": "array", "items": _TEXT}, **_FILTERS),
    _declare("find_matches", "Most recent matches, optionally by team and opponent.",
             [], team=_TEXT, opponent=_TEXT, **_FILTERS),
    _declare("match_scorecard", "Full scorecard of one match.", ["match_id"], match_id=_TEXT),
    _declare(
        "explain_delivery",
        "Model probabilities of runs and wicket before one men's T20 delivery, with SHAP "
        "contributions. over and ball are counted from 1; innings is 1 or 2.",
        ["match_id", "innings", "over", "ball"], match_id=_TEXT, innings=_INT, over=_INT,
        ball=_INT, runs_class={"type": "integer", "description":
                               "Which runs outcome to explain, 0-6 (6 means 6 or more)."},
    ),
    _declare("list_video_analyses", "Recent video analysis jobs, newest first.", []),
    _declare("video_analysis", "Tracking, pose coverage and timeline of one video job.",
             ["job_id"], job_id=_TEXT),
]


def run(name: str, arguments: Any) -> dict:
    """Validate and run one tool call. Raises ToolError with a message safe to show."""
    if name not in TOOLS:
        raise ToolError("Unknown tool.")
    schema, function = TOOLS[name]
    try:
        args = schema.model_validate(arguments if arguments is not None else {})
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(map(str, e["loc"])) or "?" for e in exc.errors()}))
        raise ToolError(f"Invalid arguments: {fields}") from None
    try:
        result = function(args)
    except ToolError:
        raise
    except Exception:  # never hand internal paths or SQL to the model
        import logging

        logging.getLogger(__name__).exception("tool %s failed", name)
        raise ToolError("The tool failed on the server.") from None
    # Plain JSON types only (dates become strings).
    return json.loads(json.dumps(result, default=str))
