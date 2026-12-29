"""A tiny hand-written match in Cricsheet JSON form, built to exercise scoring rules.

Innings 1 (Reds): 15 off the bat and extras plus 5 penalty runs = 20/2 in 2.0 overs.
  over 1, bowler X: 4 (A), wide, no-ball + 6 (A), bye 2, dot, leg-bye 1, dot, B out bowled
  over 2, bowler Y: maiden (six dots; A run out on the 3rd, C retires hurt on the 4th)
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

PEOPLE = {name: f"id-{name}" for name in ("A", "B", "C", "D", "E", "X", "Y")}


def _ball(batter, non_striker, bowler, runs=0, extras=None, wicket=None):
    extra_total = sum((extras or {}).values())
    ball = {
        "batter": batter,
        "non_striker": non_striker,
        "bowler": bowler,
        "runs": {"batter": runs, "extras": extra_total, "total": runs + extra_total},
    }
    if extras:
        ball["extras"] = extras
    if wicket:
        ball["wickets"] = [wicket]
    return ball


def sample_match() -> dict:
    first_over = [
        _ball("A", "B", "X", runs=4),
        _ball("A", "B", "X", extras={"wides": 1}),
        _ball("A", "B", "X", runs=6, extras={"noballs": 1}),
        _ball("A", "B", "X", extras={"byes": 2}),
        _ball("A", "B", "X"),
        _ball("A", "B", "X", extras={"legbyes": 1}),
        _ball("A", "B", "X"),
        _ball("B", "A", "X", wicket={"kind": "bowled", "player_out": "B"}),
    ]
    run_out = {"kind": "run out", "player_out": "A", "fielders": [{"name": "E"}]}
    hurt = {"kind": "retired hurt", "player_out": "C"}
    second_over = [
        _ball("C", "A", "Y"),
        _ball("C", "A", "Y"),
        _ball("C", "A", "Y", wicket=run_out),
        _ball("C", "D", "Y", wicket=hurt),
        _ball("D", "B", "Y"),
        _ball("D", "B", "Y"),
    ]
    return {
        "meta": {"data_version": "1.3.0", "created": "2024-01-02", "revision": 1},
        "info": {
            "balls_per_over": 6,
            "dates": ["2024-01-01"],
            "gender": "male",
            "match_type": "T20",
            "team_type": "international",
            "teams": ["Reds", "Blues"],
            "outcome": {"winner": "Blues", "by": {"wickets": 10}},
            "players": {"Reds": ["A", "B", "C", "D"], "Blues": ["E", "X", "Y"]},
            "registry": {"people": PEOPLE},
            "season": "2024",
            "toss": {"winner": "Reds", "decision": "bat"},
            "venue": "Test Ground",
        },
        "innings": [
            {
                "team": "Reds",
                "penalty_runs": {"post": 5},
                "overs": [
                    {"over": 0, "deliveries": first_over},
                    {"over": 1, "deliveries": second_over},
                ],
            },
            {
                "team": "Blues",
                "target": {"runs": 17, "overs": 20},
                "overs": [{"over": 0, "deliveries": [_ball("E", "X", "A", runs=6)]}],
            },
            {
                "team": "Blues",
                "super_over": True,
                "overs": [{"over": 0, "deliveries": [_ball("E", "X", "A", runs=4)]}],
            },
        ],
    }


def write_archive(path: Path, matches: dict[str, object]) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for match_id, doc in matches.items():
            text = doc if isinstance(doc, str) else json.dumps(doc)
            bundle.writestr(f"{match_id}.json", text)
        bundle.writestr("README.txt", "not a match")
    return path
