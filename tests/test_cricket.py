"""Cricsheet ingestion, scoring rules and the /api/cricket endpoints."""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import duckdb
import pytest
from cricket_fixtures import sample_match, write_archive
from fastapi.testclient import TestClient

from tactivision.api.app import app
from tactivision.cricket import stats
from tactivision.cricket.ingest import ingest_archive
from tactivision.cricket.parse import UnsupportedMatch, parse_match

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("cricket")
    archive = write_archive(folder / "all_json.zip", {"m1": sample_match()})
    (folder / "names.csv").write_text("identifier,name\nid-A,Alexander Example\n", encoding="utf-8")
    target = folder / "cricket.duckdb"
    result = ingest_archive(archive, target)
    assert result["failures"] == []
    return target


@pytest.fixture
def con(database: Path):
    connection = duckdb.connect(str(database), read_only=True)
    yield connection
    connection.close()


@pytest.fixture
def client(database: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("TACTIVISION_CRICKET_DB", str(database))
    return TestClient(app)


def test_ingest_counts(con):
    counts = {
        table: con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("matches", "innings", "deliveries", "wickets", "match_players")
    }
    assert counts == {
        "matches": 1, "innings": 3, "deliveries": 16, "wickets": 3, "match_players": 7
    }


def test_bad_files_are_reported_not_hidden(tmp_path: Path):
    old = sample_match()
    old["meta"]["data_version"] = "2.0.0"
    archive = write_archive(
        tmp_path / "a.zip", {"good": sample_match(), "broken": "{not json", "future": old}
    )
    result = ingest_archive(archive, tmp_path / "db.duckdb")
    assert result["counts"]["matches"] == 1
    assert len(result["failures"]) == 2


def test_failed_load_keeps_the_previous_database(tmp_path: Path):
    target = tmp_path / "db.duckdb"
    ingest_archive(write_archive(tmp_path / "good.zip", {"m1": sample_match()}), target)
    with pytest.raises(ValueError):
        ingest_archive(write_archive(tmp_path / "bad.zip", {"m": "{"}), target)
    check = duckdb.connect(str(target), read_only=True)
    assert check.execute("SELECT count(*) FROM matches").fetchone()[0] == 1
    check.close()
    assert not (tmp_path / "db.duckdb.building").exists()


def test_parse_rejects_incomplete_match():
    doc = sample_match()
    del doc["info"]["dates"]
    with pytest.raises(UnsupportedMatch):
        parse_match("x", doc)


def test_scorecard_scoring_rules(con):
    first = stats.scorecard(con, "m1")["innings"][0]
    # 4 + wide 1 + (6 + nb 1) + byes 2 + leg-bye 1 = 15, plus 5 penalty runs.
    assert (first["runs"], first["wickets"], first["overs"]) == (20, 2, "2")
    assert first["extras"] == {
        "wides": 1, "noballs": 1, "byes": 2, "legbyes": 1, "penalty": 5, "total": 10
    }
    batting = {b["name"]: b for b in first["batting"]}
    # The wide is not a ball faced; the no-ball is.
    assert (batting["A"]["runs"], batting["A"]["balls"]) == (10, 6)
    assert (batting["A"]["fours"], batting["A"]["sixes"]) == (1, 1)
    assert batting["A"]["dismissal"] == "run out (E)"
    assert batting["B"]["dismissal"] == "b X"
    assert batting["C"]["dismissal"] == "retired hurt"
    bowling = {b["name"]: b for b in first["bowling"]}
    # Byes, leg-byes and penalties are not charged to the bowler.
    assert (bowling["X"]["overs"], bowling["X"]["runs"], bowling["X"]["wickets"]) == ("1", 12, 1)
    # A run out and a retirement are not the bowler's wickets.
    assert (bowling["Y"]["maidens"], bowling["Y"]["runs"], bowling["Y"]["wickets"]) == (1, 0, 0)


def test_career_batting_and_not_outs(con):
    [line] = stats.batting(con, "id-A", stats.Filters())
    assert (line["innings"], line["not_outs"], line["runs"], line["balls"]) == (1, 0, 10, 6)
    assert (line["average"], line["strike_rate"]) == (10.0, 166.67)
    [retired] = stats.batting(con, "id-C", stats.Filters())
    assert (retired["not_outs"], retired["average"]) == (1, None)


def test_super_over_is_excluded_from_career_figures(con):
    [line] = stats.batting(con, "id-E", stats.Filters())
    assert (line["innings"], line["runs"]) == (1, 6)
    [bowled] = stats.bowling(con, "id-A", stats.Filters())
    assert (bowled["balls"], bowled["runs"]) == (1, 6)


def test_career_bowling(con):
    [line] = stats.bowling(con, "id-X", stats.Filters())
    assert (line["balls"], line["runs"], line["wickets"], line["best"]) == (6, 12, 1, "1/12")
    assert (line["economy"], line["average"]) == (12.0, 12.0)


def test_filters(con):
    assert stats.batting(con, "id-A", stats.Filters(match_type="Test")) == []
    assert stats.batting(con, "id-A", stats.Filters(date_from=date(2025, 1, 1))) == []
    assert len(stats.batting(con, "id-A", stats.Filters(match_type="T20", gender="male"))) == 1


def test_search_uses_alternative_names_and_escapes_wildcards(con):
    assert [p["player_id"] for p in stats.search_players(con, "Alexander")] == ["id-A"]
    assert stats.search_players(con, "%%") == []


@pytest.mark.parametrize(
    "match, expected",
    [
        ({"winner": "Reds", "by_runs": 1}, "Reds won by 1 run"),
        ({"winner": "Reds", "by_innings": 1, "by_runs": 76}, "Reds won by an innings and 76 runs"),
        ({"winner": "Reds", "by_wickets": 5, "method": "D/L"}, "Reds won by 5 wickets (D/L)"),
        ({"result": "tie", "tiebreak_winner": "Reds"}, "Tie (Reds won the tie-break)"),
        ({"result": "no result"}, "No result"),
    ],
)
def test_result_text(match, expected):
    assert stats.result_text(match) == expected


def test_api_happy_path(client: TestClient):
    status = client.get("/api/cricket/status").json()
    assert status["ready"] is True and status["matches"] == 1
    assert "ODC-By" in status["attribution"]
    [hit] = client.get("/api/cricket/players", params={"q": "Alexander"}).json()
    batting = client.get(f"/api/cricket/players/{hit['player_id']}/batting")
    assert batting.status_code == 200 and batting.json()[0]["runs"] == 10
    bowling = client.get("/api/cricket/players/id-X/bowling")
    assert bowling.json()[0]["wickets"] == 1
    [match] = client.get("/api/cricket/matches", params={"team": "red"}).json()
    assert match["result_text"] == "Blues won by 10 wickets"
    card = client.get(f"/api/cricket/matches/{match['match_id']}")
    assert card.status_code == 200
    assert [i["super_over"] for i in card.json()["innings"]] == [False, False, True]


def test_api_errors(client: TestClient):
    assert client.get("/api/cricket/matches/nope").status_code == 404
    assert client.get("/api/cricket/players/nope/batting").status_code == 404
    assert client.get("/api/cricket/players", params={"q": "a"}).status_code == 422
    assert client.get("/api/cricket/matches", params={"date_from": "soon"}).status_code == 422


def test_api_without_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TACTIVISION_CRICKET_DB", str(tmp_path / "absent.duckdb"))
    client = TestClient(app)
    status = client.get("/api/cricket/status")
    assert status.status_code == 200 and status.json()["ready"] is False
    missing = client.get("/api/cricket/matches")
    assert missing.status_code == 503 and "cricket_ingest.py" in missing.json()["detail"]


def test_cricket_page_is_served(client: TestClient):
    assert "Cricket statistics" in client.get("/cricket/").text
    assert client.get("/cricket/cricket.js").status_code == 200


def test_private_and_database_paths_are_ignored():
    paths = ["data/private/uj-aqa/clip.npz", "data/cricket/cricket.duckdb", "data/private/model.pt"]
    try:
        result = subprocess.run(
            ["git", "check-ignore", *paths], cwd=ROOT, capture_output=True, text=True
        )
    except FileNotFoundError:
        pytest.skip("git not available")
    if result.returncode == 128:
        pytest.skip("not a git checkout")
    assert result.stdout.split() == paths
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {"data/private/", "data/cricket/"} <= set(dockerignore)


def test_published_figures_fixture_is_complete():
    fixture = json.loads(
        (ROOT / "tests" / "data" / "published_scorecards.json").read_text(encoding="utf-8")
    )
    assert len(fixture["matches"]) == 8
    for match in fixture["matches"]:
        assert match["source"].startswith("https://en.wikipedia.org/wiki/")
        assert all(i["batting"] and i["bowling"] and i["runs"] for i in match["innings"])
