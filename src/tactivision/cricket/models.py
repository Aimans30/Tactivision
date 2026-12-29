"""Typed API responses."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel


class Status(BaseModel):
    ready: bool
    matches: int = 0
    deliveries: int = 0
    first_match: date | None = None
    last_match: date | None = None
    ingested_at: str | None = None
    source_sha256: str | None = None
    attribution: str
    coverage_note: str
    detail: str | None = None


class PlayerHit(BaseModel):
    player_id: str
    name: str
    matches: int
    teams: list[str]
    first_match: date
    last_match: date


class BattingLine(BaseModel):
    format: str
    team_type: str | None
    matches: int
    innings: int
    not_outs: int
    runs: int
    balls: int
    fours: int
    sixes: int
    highest: int
    highest_not_out: bool
    fifties: int
    hundreds: int
    average: float | None
    strike_rate: float | None


class BowlingLine(BaseModel):
    format: str
    team_type: str | None
    matches: int
    innings: int
    balls: int
    maidens: int
    runs: int
    wickets: int
    best: str
    five_wickets: int
    average: float | None
    economy: float | None
    strike_rate: float | None


class MatchSummary(BaseModel):
    match_id: str
    start_date: date
    format: str
    team_type: str | None
    gender: str | None
    team1: str
    team2: str
    venue: str | None
    event_name: str | None
    result_text: str


class BatterCard(BaseModel):
    name: str
    player_id: str
    dismissal: str
    runs: int
    balls: int
    fours: int
    sixes: int
    strike_rate: float | None


class BowlerCard(BaseModel):
    name: str
    player_id: str
    overs: str
    maidens: int
    runs: int
    wickets: int
    wides: int
    noballs: int
    economy: float | None


class Extras(BaseModel):
    total: int
    wides: int
    noballs: int
    byes: int
    legbyes: int
    penalty: int


class InningsCard(BaseModel):
    innings_no: int
    batting_team: str
    super_over: bool
    declared: bool
    runs: int
    wickets: int
    overs: str
    extras: Extras
    batting: list[BatterCard]
    bowling: list[BowlerCard]


class Scorecard(BaseModel):
    match: MatchSummary
    innings: list[InningsCard]
    attribution: str
