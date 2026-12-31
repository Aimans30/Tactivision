"""Compare database scorecards with published ones for a sample of matches.

Published figures come from Wikipedia scorecard tables (text CC BY-SA 4.0) and are
stored in ``tests/data/published_scorecards.json``. ``--fetch`` refreshes them.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import duckdb

from tactivision.cricket import stats
from tactivision.cricket.config import PROJECT_ROOT, USER_AGENT, db_path

FIXTURE = PROJECT_ROOT / "tests" / "data" / "published_scorecards.json"

# (Wikipedia page, first day of the match, the two teams as Cricsheet names them)
SAMPLE = [
    ("2019_Cricket_World_Cup_final", "2019-07-14", ("England", "New Zealand")),
    ("2023_Cricket_World_Cup_final", "2023-11-19", ("India", "Australia")),
    ("2022_Women's_Cricket_World_Cup_final", "2022-04-03", ("Australia", "England")),
    ("2022_Men's_T20_World_Cup_final", "2022-11-13", ("Pakistan", "England")),
    ("2024_Men's_T20_World_Cup_final", "2024-06-29", ("India", "South Africa")),
    ("2021_World_Test_Championship_final", "2021-06-18", ("India", "New Zealand")),
    ("2023_World_Test_Championship_final", "2023-06-07", ("Australia", "India")),
    ("2025_World_Test_Championship_final", "2025-06-11", ("Australia", "South Africa")),
]

# Published under a later or longer name than Cricsheet's scorecard uses.
ALIASES = {
    "Katherine Sciver-Brunt": "KH Brunt",
    "Nat Sciver-Brunt": "NR Sciver",
    "Danni Wyatt-Hodge": "DN Wyatt",
    "Mohammad Wasim Jr.": "Mohammad Wasim",
}

# Differences traced to the other side. Anything not listed here fails the run.
KNOWN_DIFFERENCES = {
    "innings 2 bowling Haris Rauf overs: published 2, ours 4":
        "Wikipedia typo: its bowler overs add to 17 of 19, and 23 runs at 5.75 is 4 overs",
    "innings 1 bowling Marco Jansen overs: published 15, ours 14":
        "Wikipedia typo: its bowler overs exceed the innings by one, and 49 at 3.50 is 14 overs",
}
# Cricsheet matches whose recorded run margin disagrees with their own deliveries.
KNOWN_MARGIN_ERRORS = {
    "1318396": (102, 103),
    "1495657": (46, 45),
    "1506668": (12, 11),
    "1536405": (83, 84),
}


def _fields(template: str) -> dict[str, str]:
    """``{{Cricket match ... |a=1|b=[[x|y]]}}`` to a dict of cleaned values."""
    text = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->", "", template)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = text.replace("'''", "")
    return {
        key.strip(): value.strip()
        for key, value in re.findall(r"\|\s*([\w-]+)\s*=([^|}]*)", text)
    }


def _number(value: str) -> int | None:
    found = re.match(r"\s*(\d+)", value or "")
    return int(found.group(1)) if found else None


def _player(value: str) -> str:
    return re.sub(r"\{\{.*?\}\}|\(.*?\)|[†*]", "", value).strip()


def _totals(innings: dict, status: str, runs: str) -> None:
    overs = re.search(r"([\d.]+)\s*overs", status)
    wickets = re.search(r"(\d+)\s*(?:wickets?|wkts?)", status)
    innings["runs"] = _number(runs)
    innings["overs"] = overs.group(1) if overs else None
    innings["wickets"] = int(wickets.group(1)) if wickets else 10 if "all out" in status else None


def parse_scorecard(wikitext: str) -> list[dict]:
    innings: list[dict] = []
    for line in wikitext.splitlines():
        if "Cricket match batting box begin" in line:
            innings.append({"batting": [], "bowling": [], "extras": None, "runs": None,
                            "wickets": None, "overs": None})
        elif "Cricket match batsman status" in line and innings:
            row = _fields(line)
            name, current = row.get("player", ""), innings[-1]
            if name.startswith("Extras"):
                current["extras"] = _number(row.get("runs", ""))
            elif name.startswith("Total"):
                _totals(current, row.get("status", ""), row.get("runs", ""))
            elif _number(row.get("runs", "")) is not None and "did not" not in row.get("status", ""):
                current["batting"].append(
                    {"name": _player(name), **{
                        k: _number(row.get(w, ""))
                        for k, w in (("runs", "runs"), ("balls", "balls"),
                                     ("fours", "4s"), ("sixes", "6s"))
                    }}
                )
        elif line.startswith("|") and innings and innings[-1]["runs"] is None and "||" in line:
            # Some pages write the extras and total as ordinary table rows.
            cells = [c.strip().replace("'''", "") for c in line.lstrip("|").split("||")]
            if cells[0] == "Extras":
                innings[-1]["extras"] = _number(re.sub(r"\{\{[^|}]*\|[^|}]*\|", "", cells[2]))
            elif cells[0].endswith(("Total", "Total}}")):
                _totals(innings[-1], cells[1], cells[2])
        elif "Cricket match bowler status" in line and innings:
            row = _fields(line)
            innings[-1]["bowling"].append(
                {"name": _player(row.get("bowler", "")), "overs": row.get("overs"),
                 "maidens": _number(row.get("maiden", "")), "runs": _number(row.get("runs", "")),
                 "wickets": _number(row.get("wickets", ""))}
            )
    return innings


def fetch() -> None:
    matches = []
    for page, day, teams in SAMPLE:
        query = urllib.parse.urlencode({"title": page, "action": "raw"})
        url = f"https://en.wikipedia.org/w/index.php?{query}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            innings = parse_scorecard(response.read().decode("utf-8"))
        if not innings:
            raise SystemExit(f"No scorecard tables found on {page}")
        source = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(page)}"
        matches.append({"source": source, "date": day, "teams": teams, "innings": innings})
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"retrieved": date.today().isoformat(), "licence": "CC BY-SA 4.0", "matches": matches}
    FIXTURE.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _match_player(published: str, ours: list[dict]) -> dict | None:
    """Cricsheet writes 'MJ Guptill' where Wikipedia writes 'Martin Guptill'."""
    words = ALIASES.get(published, published).lower().split()
    for test in (
        lambda n: n == words,
        lambda n: n[-1] == words[-1] and n[0][0] == words[0][0],
        lambda n: n[-1] == words[-1],
    ):
        found = [row for row in ours if test(row["name"].lower().split())]
        if len(found) == 1:
            return found[0]
    return None


def compare(published: dict, card: dict) -> tuple[int, list[str]]:
    """Return the number of figures checked and a description of each difference."""
    checked, differences = 0, []

    def check(label: str, theirs: object, ours: object) -> None:
        nonlocal checked
        if theirs is None:
            return
        checked += 1
        if theirs != ours:
            differences.append(f"{label}: published {theirs}, ours {ours}")

    ours = [i for i in card["innings"] if not i["super_over"]]
    check("number of innings", len(published["innings"]), len(ours))
    for number, (theirs, mine) in enumerate(zip(published["innings"], ours), start=1):
        where = f"innings {number}"
        for key in ("runs", "wickets", "overs"):
            check(f"{where} {key}", theirs[key], mine[key])
        check(f"{where} extras", theirs["extras"], mine["extras"]["total"])
        for kind, keys in (("batting", ("runs", "balls", "fours", "sixes")),
                           ("bowling", ("overs", "maidens", "runs", "wickets"))):
            for row in theirs[kind]:
                found = _match_player(row["name"], mine[kind])
                if found is None:
                    differences.append(f"{where} {kind}: cannot match {row['name']!r}")
                    continue
                for key in keys:
                    check(f"{where} {kind} {row['name']} {key}", row[key], found[key])
    return checked, differences


def find_match(con: duckdb.DuckDBPyConnection, day: str, teams: list[str]) -> str:
    rows = con.execute(
        "SELECT match_id FROM matches WHERE start_date = ? AND team1 IN (?, ?) "
        "AND team2 IN (?, ?) AND team_type = 'international' AND gender = ?",
        [day, *teams, *teams, "female" if teams == ["Australia", "England"] else "male"],
    ).fetchall()
    if len(rows) != 1:
        raise SystemExit(f"Expected one match on {day} for {teams}, found {len(rows)}")
    return rows[0][0]


def career_check(con: duckdb.DuckDBPyConnection, day: str, card: dict) -> tuple[int, list[str]]:
    """The career queries, narrowed to the match day, must reproduce the scorecard."""
    only = stats.Filters(
        team_type="international", date_from=date.fromisoformat(day),
        date_to=date.fromisoformat(day), match_type=card["match"]["format"],
    )
    innings = [i for i in card["innings"] if not i["super_over"]]
    checked, differences = 0, []
    for kind, query, keys in (
        ("batting", stats.batting, ("runs", "balls", "fours", "sixes")),
        ("bowling", stats.bowling, ("balls", "maidens", "runs", "wickets")),
    ):
        expected: dict[str, dict[str, int]] = {}
        for entry in (row for inn in innings for row in inn[kind]):
            values = dict(entry)
            if kind == "bowling":
                whole, _, rest = entry["overs"].partition(".")
                values["balls"] = int(whole) * 6 + int(rest or 0)
            total = expected.setdefault(entry["player_id"], dict.fromkeys(keys, 0))
            for key in keys:
                total[key] += values[key]
        for player_id, total in expected.items():
            lines = query(con, player_id, only)
            for key in keys:
                checked += 1
                found = sum(line[key] for line in lines)
                if found != total[key]:
                    differences.append(f"{kind} {player_id} {key}: card {total[key]}, career {found}")
    return checked, differences


def margin_check(con: duckdb.DuckDBPyConnection) -> tuple[int, list[tuple]]:
    """Every win by runs must equal the difference between the two sides' totals."""
    rows = con.execute(
        """
        WITH totals AS (
            SELECT i.match_id, i.batting_team,
                   sum(coalesce(d.runs, 0) + i.penalty_runs_pre + i.penalty_runs_post) AS runs
            FROM innings i
            LEFT JOIN (SELECT match_id, innings_no, sum(runs_total) AS runs
                       FROM deliveries GROUP BY ALL) d USING (match_id, innings_no)
            WHERE NOT i.super_over GROUP BY ALL
        )
        SELECT m.match_id, m.by_runs, w.runs - l.runs
        FROM matches m
        JOIN totals w ON w.match_id = m.match_id AND w.batting_team = m.winner
        JOIN totals l ON l.match_id = m.match_id AND l.batting_team <> m.winner
        WHERE m.by_runs IS NOT NULL AND m.method IS NULL
        ORDER BY m.match_id
        """
    ).fetchall()
    return len(rows), [row for row in rows if row[1] != row[2]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="refresh the published figures")
    args = parser.parse_args()
    if args.fetch:
        fetch()

    published = json.loads(FIXTURE.read_text(encoding="utf-8"))
    con = duckdb.connect(str(db_path()), read_only=True)
    total_checked = total_different = career_checked = 0
    career_different: list[str] = []
    for match in published["matches"]:
        match_id = find_match(con, match["date"], match["teams"])
        card = stats.scorecard(con, match_id)
        checked, differences = compare(match, card)
        in_career, career_wrong = career_check(con, match["date"], card)
        career_checked += in_career
        career_different += career_wrong
        unexplained = [line for line in differences if line not in KNOWN_DIFFERENCES]
        total_checked += checked
        total_different += len(unexplained)
        print(f"{match['date']} {' v '.join(match['teams'])} (id {match_id}): "
              f"{checked} figures, {len(differences)} differences, {len(unexplained)} unexplained")
        for line in differences:
            reason = KNOWN_DIFFERENCES.get(line)
            print(f"    {line}" + (f"  [{reason}]" if reason else ""))
    print(f"TOTAL: {total_checked} figures, {total_different} unexplained differences")
    print(f"Career queries vs scorecards: {career_checked} figures, "
          f"{len(career_different)} differences")
    for line in career_different[:25]:
        print("    " + line)
    matches, wrong = margin_check(con)
    print(f"Run-margin check: {matches} matches, {len(wrong)} disagree")
    wrong = [r for r in wrong if KNOWN_MARGIN_ERRORS.get(r[0]) != (r[1], r[2])]
    print(f"    {len(wrong)} of those are unexplained")
    for row in wrong[:25]:
        print(f"    match {row[0]}: recorded margin {row[1]}, computed {row[2]}")
    con.close()
    return 1 if total_different or career_different or wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
