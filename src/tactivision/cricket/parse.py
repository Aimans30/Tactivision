"""Turn one Cricsheet JSON match into flat table rows. No database access here."""

from __future__ import annotations

from datetime import date
from typing import Any

SUPPORTED_MAJOR_VERSION = "1"


class UnsupportedMatch(ValueError):
    """The file is not a Cricsheet match this parser understands."""


def _overs(value: object) -> float | None:
    return None if value is None else float(value)


def parse_match(match_id: str, doc: dict[str, Any]) -> dict[str, list[dict]]:
    """Return rows for the ``matches``, ``innings``, ``deliveries``, ``wickets`` and
    ``match_players`` tables."""
    version = str(doc.get("meta", {}).get("data_version", ""))
    if version.split(".")[0] != SUPPORTED_MAJOR_VERSION:
        raise UnsupportedMatch(f"{match_id}: unsupported data_version {version!r}")
    info = doc.get("info")
    if not info or len(info.get("teams", [])) != 2 or not info.get("dates"):
        raise UnsupportedMatch(f"{match_id}: missing info, teams or dates")

    teams = info["teams"]
    registry = info.get("registry", {}).get("people", {})
    outcome = info.get("outcome", {})
    margin = outcome.get("by", {})
    event = info.get("event", {})
    toss = info.get("toss", {})

    def person(name: str) -> str:
        # Every listed person has a registry id; fall back to the name if one is absent.
        return registry.get(name) or f"name:{name}"

    match = {
        "match_id": match_id,
        "match_type": info["match_type"],
        "team_type": info.get("team_type"),
        "gender": info.get("gender"),
        "balls_per_over": int(info.get("balls_per_over", 6)),
        "scheduled_overs": info.get("overs"),
        "start_date": date.fromisoformat(info["dates"][0]),
        "end_date": date.fromisoformat(max(info["dates"])),
        "season": str(info.get("season", "")),
        "event_name": event.get("name"),
        "venue": info.get("venue"),
        "city": info.get("city"),
        "team1": teams[0],
        "team2": teams[1],
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
        # A tie settled by super over or bowl-out keeps result='tie' with no outright winner.
        "winner": outcome.get("winner"),
        "tiebreak_winner": outcome.get("eliminator") or outcome.get("bowl_out"),
        "result": outcome.get("result"),
        "method": outcome.get("method"),
        "by_runs": margin.get("runs"),
        "by_wickets": margin.get("wickets"),
        "by_innings": margin.get("innings"),
    }

    innings_rows: list[dict] = []
    delivery_rows: list[dict] = []
    wicket_rows: list[dict] = []
    for innings_no, innings in enumerate(doc.get("innings", []), start=1):
        batting = innings["team"]
        penalty = innings.get("penalty_runs", {})
        target = innings.get("target", {})
        innings_rows.append(
            {
                "match_id": match_id,
                "innings_no": innings_no,
                "batting_team": batting,
                "bowling_team": teams[1] if batting == teams[0] else teams[0],
                "super_over": bool(innings.get("super_over")),
                "declared": bool(innings.get("declared")),
                "forfeited": bool(innings.get("forfeited")),
                "penalty_runs_pre": int(penalty.get("pre", 0)),
                "penalty_runs_post": int(penalty.get("post", 0)),
                "target_runs": target.get("runs"),
                "target_overs": _overs(target.get("overs")),
            }
        )
        seq = 0
        for over in innings.get("overs", []):
            for ball in over["deliveries"]:
                seq += 1
                runs = ball["runs"]
                extras = ball.get("extras", {})
                delivery_rows.append(
                    {
                        "match_id": match_id,
                        "innings_no": innings_no,
                        "over_no": int(over["over"]),
                        "seq": seq,
                        "batter": ball["batter"],
                        "batter_id": person(ball["batter"]),
                        "bowler": ball["bowler"],
                        "bowler_id": person(ball["bowler"]),
                        "non_striker": ball["non_striker"],
                        "non_striker_id": person(ball["non_striker"]),
                        "runs_batter": int(runs["batter"]),
                        "runs_extras": int(runs["extras"]),
                        "runs_total": int(runs["total"]),
                        "non_boundary": bool(runs.get("non_boundary")),
                        "wides": int(extras.get("wides", 0)),
                        "noballs": int(extras.get("noballs", 0)),
                        "byes": int(extras.get("byes", 0)),
                        "legbyes": int(extras.get("legbyes", 0)),
                        "penalty": int(extras.get("penalty", 0)),
                    }
                )
                for wicket in ball.get("wickets", []):
                    fielders = ", ".join(
                        f["name"] for f in wicket.get("fielders", []) if f.get("name")
                    )
                    wicket_rows.append(
                        {
                            "match_id": match_id,
                            "innings_no": innings_no,
                            "seq": seq,
                            "kind": wicket["kind"],
                            "player_out": wicket["player_out"],
                            "player_out_id": person(wicket["player_out"]),
                            "fielders": fielders or None,
                        }
                    )

    player_rows = [
        {"match_id": match_id, "team": team, "player": name, "player_id": person(name)}
        for team, names in info.get("players", {}).items()
        for name in names
    ]
    return {
        "matches": [match],
        "innings": innings_rows,
        "deliveries": delivery_rows,
        "wickets": wicket_rows,
        "match_players": player_rows,
    }
