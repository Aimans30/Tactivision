"""/api/cricket endpoints. The database is opened read-only per request."""

from __future__ import annotations

from datetime import date
from typing import Iterator

import duckdb
from fastapi import APIRouter, Depends, HTTPException, Query

from tactivision.cricket import ATTRIBUTION, SCHEMA_VERSION, stats
from tactivision.cricket.config import db_path
from tactivision.cricket.models import (
    BattingLine,
    BowlingLine,
    MatchSummary,
    PlayerHit,
    Scorecard,
    Status,
)

router = APIRouter(prefix="/api/cricket", tags=["cricket"])

COVERAGE_NOTE = (
    "Figures cover only matches present in Cricsheet, so they can differ from official career "
    "records."
)
_MISSING = "Cricket database not built. Run: python scripts/cricket_ingest.py --download"


def _open() -> duckdb.DuckDBPyConnection:
    path = db_path()
    if not path.is_file():
        raise HTTPException(503, _MISSING)
    try:
        con = duckdb.connect(str(path), read_only=True)
        version = con.execute("SELECT schema_version FROM ingest_meta").fetchone()[0]
    except duckdb.Error as exc:
        raise HTTPException(503, "Cricket database cannot be read; rebuild it.") from exc
    if version != SCHEMA_VERSION:
        con.close()
        raise HTTPException(503, "Cricket database is from another schema version; rebuild it.")
    return con


def connection() -> Iterator[duckdb.DuckDBPyConnection]:
    con = _open()
    try:
        yield con
    finally:
        con.close()


def filters(
    match_type: str | None = None,
    team_type: str | None = None,
    gender: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> stats.Filters:
    return stats.Filters(match_type, team_type, gender, date_from, date_to)


@router.get("/status", response_model=Status)
def get_status() -> dict:
    base = {"attribution": ATTRIBUTION, "coverage_note": COVERAGE_NOTE}
    try:
        con = _open()
    except HTTPException as exc:
        return {**base, "ready": False, "detail": exc.detail}
    try:
        return {**base, "ready": True, **stats.status(con)}
    finally:
        con.close()


@router.get("/players", response_model=list[PlayerHit])
def get_players(
    q: str = Query(..., min_length=2, max_length=60),
    limit: int = Query(20, ge=1, le=100),
    con: duckdb.DuckDBPyConnection = Depends(connection),
) -> list[dict]:
    return stats.search_players(con, q, limit)


def _require_player(con: duckdb.DuckDBPyConnection, player_id: str) -> None:
    if not stats.player_exists(con, player_id):
        raise HTTPException(404, "Unknown player_id")


@router.get("/players/{player_id}/batting", response_model=list[BattingLine])
def get_batting(
    player_id: str,
    chosen: stats.Filters = Depends(filters),
    con: duckdb.DuckDBPyConnection = Depends(connection),
) -> list[dict]:
    _require_player(con, player_id)
    return stats.batting(con, player_id, chosen)


@router.get("/players/{player_id}/bowling", response_model=list[BowlingLine])
def get_bowling(
    player_id: str,
    chosen: stats.Filters = Depends(filters),
    con: duckdb.DuckDBPyConnection = Depends(connection),
) -> list[dict]:
    _require_player(con, player_id)
    return stats.bowling(con, player_id, chosen)


@router.get("/matches", response_model=list[MatchSummary])
def get_matches(
    team: str | None = Query(None, max_length=60),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    chosen: stats.Filters = Depends(filters),
    con: duckdb.DuckDBPyConnection = Depends(connection),
) -> list[dict]:
    return stats.list_matches(con, chosen, team=team, limit=limit, offset=offset)


@router.get("/matches/{match_id}", response_model=Scorecard)
def get_scorecard(match_id: str, con: duckdb.DuckDBPyConnection = Depends(connection)) -> dict:
    card = stats.scorecard(con, match_id)
    if card is None:
        raise HTTPException(404, "Unknown match_id")
    return {**card, "attribution": ATTRIBUTION}
