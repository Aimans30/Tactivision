"""AI analyst: tools, grounding, access control, limits, provider failures. No network."""

from __future__ import annotations

import copy
import importlib
import io
import json
import urllib.error

import duckdb
import numpy as np
import pytest
from cricket_fixtures import sample_match, write_archive

from tactivision.analyst import access, agent, gemini, grounding, tools
from tactivision.cricket.ingest import ingest_archive
from tactivision.video_analysis.jobs import JobStore

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

app_module = importlib.import_module("tactivision.api.app")

TOKEN = "t0ken-" + "x" * 30
KEY = "fake-gemini-key-never-real"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    folder = tmp_path_factory.mktemp("analyst")
    archive = write_archive(folder / "a.zip", {"m1": sample_match()})
    assert ingest_archive(archive, folder / "db.duckdb")["failures"] == []
    return folder / "db.duckdb"


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path, database):
    for name in ("GOOGLE_API_KEY", "TACTIVISION_LLM_API_KEY", "TACTIVISION_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("TACTIVISION_ANALYST_TOKEN", TOKEN)
    monkeypatch.setenv("TACTIVISION_ANALYST_DB", str(tmp_path / "usage.sqlite"))
    monkeypatch.setenv("TACTIVISION_CRICKET_DB", str(database))
    monkeypatch.setenv("TACTIVISION_VIDEO_DIR", str(tmp_path / "video"))


def reply(*parts, tokens=100, finish="STOP"):
    return {"candidates": [{"content": {"role": "model", "parts": list(parts)},
                            "finishReason": finish}],
            "usageMetadata": {"totalTokenCount": tokens}}


def call(name, args, ident="c1", signature="sig-1"):
    return {"functionCall": {"id": ident, "name": name, "args": args},
            "thoughtSignature": signature}


def said(text):
    return {"text": text}


@pytest.fixture
def model(monkeypatch):
    """Scripted Gemini. ``replies`` are returned in order; ``sent`` records request bodies."""

    class Fake:
        replies: list = []
        sent: list = []

        def __call__(self, body):
            self.sent.append(copy.deepcopy(body))
            item = self.replies.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    fake = Fake()
    fake.replies, fake.sent = [], []
    monkeypatch.setattr(gemini, "generate", fake)
    return fake


@pytest.fixture
def client():
    return TestClient(app_module.app)


def post(client, question="How many runs did A score?", headers=AUTH, **extra):
    return client.post("/api/analyst/chat", json={"question": question, **extra}, headers=headers)


# ---------- tools ----------

def test_statistics_match_the_database():
    result = tools.run("player_statistics", {"player_id": "id-A"})
    line = result["data"]["batting"][0]
    assert line["runs"] == 10 and line["balls"] == 6
    assert "small sample" in result["sample_size"]
    assert "Cricsheet" in result["source"] and result["limitations"]


def test_compare_scorecard_and_find_matches():
    both = tools.run("compare_players", {"player_ids": ["id-A", "id-X"]})
    assert [p["name"] for p in both["data"]] == ["A", "X"] and len(both["sample_size"]) == 2
    found = tools.run("find_matches", {"team": "Reds", "opponent": "Blues"})["data"]
    assert [m["match_id"] for m in found] == ["m1"]
    card = tools.run("match_scorecard", {"match_id": "m1"})["data"]
    assert card["innings"][0]["runs"] == 20 and card["innings"][0]["wickets"] == 2


@pytest.mark.parametrize("name, arguments", [
    ("run_sql", {"query": "SELECT 1"}),
    ("player_statistics", {"player_id": "id-A' OR '1'='1"}),
    ("player_statistics", {"player_id": "id-A", "sql": "DROP TABLE matches"}),
    ("match_scorecard", {"match_id": "../../.env"}),
    ("video_analysis", {"job_id": "../secrets"}),
    ("compare_players", {"player_ids": ["id-A"]}),
    ("find_matches", {"match_type": "T20'; --"}),
    ("explain_delivery", {"match_id": "m1", "innings": 3, "over": 1, "ball": 1}),
    ("search_players", None),
])
def test_bad_calls_are_refused(name, arguments):
    with pytest.raises(tools.ToolError):
        tools.run(name, arguments)


def test_hostile_text_is_only_ever_a_search_value(database):
    assert tools.run("find_matches", {"team": "x' OR 1=1 --"})["data"] == []
    with duckdb.connect(str(database), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM matches").fetchone()[0] == 1


def test_unexpected_failures_do_not_leak_details(monkeypatch):
    def boom(args):
        raise RuntimeError("C:/private/path and a SELECT statement")

    monkeypatch.setitem(tools.TOOLS, "search_players", (tools.SearchPlayers, boom))
    with pytest.raises(tools.ToolError) as caught:
        tools.run("search_players", {"name": "abc"})
    assert "private" not in str(caught.value)


def test_every_declared_tool_has_a_validator():
    assert {d["name"] for d in tools.DECLARATIONS} == set(tools.TOOLS)
    for declaration in tools.DECLARATIONS:
        fields = tools.TOOLS[declaration["name"]][0].model_fields
        assert set(declaration.get("parameters", {}).get("properties", {})) == set(fields)


def test_explain_delivery_uses_real_model_outputs_and_shap(tmp_path, monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    from test_cricket_model import _matches

    from tactivision.cricket import SCHEMA_VERSION
    from tactivision.cricket.ml import features as ft

    matches = _matches()
    assert ingest_archive(write_archive(tmp_path / "a.zip", matches),
                          tmp_path / "db.duckdb")["failures"] == []
    monkeypatch.setenv("TACTIVISION_CRICKET_DB", str(tmp_path / "db.duckdb"))
    folder = tmp_path / "model"
    folder.mkdir()
    rng = np.random.default_rng(0)
    X = rng.random((400, len(ft.FEATURES))) * 10
    for task, params, labels in (
        ("wicket", {"objective": "binary"}, rng.integers(0, 2, 400)),
        ("runs", {"objective": "multiclass", "num_class": 7}, np.arange(400) % 7),
    ):
        booster = lgb.train({**params, "verbose": -1, "min_data_in_leaf": 5},
                            lgb.Dataset(X, labels), num_boost_round=5)
        booster.save_model(str(folder / f"{task}.txt"))
    (folder / "bundle.json").write_text(json.dumps({
        "run_id": "test-model", "features": ft.FEATURES, "feature_version": ft.FEATURE_VERSION,
        "schema_version": SCHEMA_VERSION, "history_prior_balls": 120,
        "class_values": [0, 1, 2, 3, 4, 5, 6],
        "calibrators": {"wicket": {"slope": 1, "intercept": 0},
                        "runs": {"scale": 1, "bias": [0] * 7}},
    }), encoding="utf-8")
    monkeypatch.setattr(tools, "model_dir", lambda: folder)
    tools._predictor.cache_clear()

    out = tools.run("explain_delivery",
                    {"match_id": "m13", "innings": 2, "over": 2, "ball": 3, "runs_class": 4})
    data = out["data"]
    con = duckdb.connect(str(tmp_path / "db.duckdb"), read_only=True)
    from tactivision.cricket.ml.predict import Predictor

    predictor = Predictor(folder)
    direct = predictor.predict_delivery(con, "m13", 2, 9)
    row = predictor.features_before(con, "m13", 2, 9)["X"]
    con.close()
    assert data["wicket_probability"] == round(direct["wicket_probability"], 4)
    assert data["expected_runs"] == round(direct["expected_runs"], 3)
    assert data["explanation"]["runs_class_explained"] == "4"
    shap = predictor.boosters["wicket"].predict(row, pred_contrib=True)[0]
    top = data["explanation"]["wicket"][0]
    assert top["shap"] == round(float(shap[ft.FEATURES.index(top["feature"])]), 4)
    assert data["evaluation_split"].startswith("in-sample")
    with pytest.raises(tools.ToolError):
        tools.run("explain_delivery", {"match_id": "m13", "innings": 2, "over": 20, "ball": 1})
    tools._predictor.cache_clear()


def test_video_results_carry_limitations_and_no_file_name(tmp_path):
    store = JobStore()
    upload = tmp_path / "up.mp4"
    upload.write_bytes(b"x")
    job = store.create(upload, filename="jane_doe_net_session.mp4", extension=".mp4",
                       video={"duration_seconds": 3.0}, selection={"x": 0.5, "y": 0.5, "t": 1})
    claimed = store.claim()
    folder = store.attempt_dir(job["job_id"], claimed["attempt"])
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({
        "video": {"duration_seconds": 3.0}, "tracking": {"followed_fraction": 0.5},
        "pose": {"frames_estimated": 40}, "selection": {"t": 1}}), encoding="utf-8")
    (folder / "timeline.json").write_text(json.dumps(
        [{"type": "lost", "label": "Tracking lost: not followed", "start": 1.5, "end": 3.0}]),
        encoding="utf-8")
    store.succeed(job["job_id"], claimed["claim"])

    listed = tools.run("list_video_analyses", {})
    result = tools.run("video_analysis", {"job_id": job["job_id"]})
    assert result["data"]["timeline"][0]["start"] == 1.5
    assert any("shot types" in text for text in result["limitations"])
    assert "jane_doe" not in json.dumps([listed, result])


# ---------- grounding ----------

DATA = [{"runs": 1234, "strike_rate": 142.86, "wicket_probability": 0.0571, "player_id": "99ab",
         "date": "2024-03-05", "start": 4.5}]


@pytest.mark.parametrize("answer", [
    "They scored 1,234 runs at a strike rate of 142.86 (about 143).",
    "The wicket probability is 5.7% in this T20 (IT20) match on 5 March 2024.",
    "1. Tracking was lost at 4.5s.\n2. The data does not cover 4s or 6s.",
])
def test_figures_from_the_data_pass(answer):
    assert grounding.unsupported(answer, DATA) == []


@pytest.mark.parametrize("answer, invented", [
    ("They scored 1,300 runs.", "1,300"),
    ("The strike rate is 142.5.", "142.5"),
    ("The probability is 57%.", "57"),
    ("Tracking was lost at 6.2s.", "6.2"),
    ("The player id suggests 99 wickets.", "99"),
])
def test_invented_figures_are_caught(answer, invented):
    assert grounding.unsupported(answer, DATA) == [invented]


# ---------- the tool loop ----------

def test_tool_results_go_back_with_ids_and_signatures(client, model):
    turn = call("player_statistics", {"player_id": "id-A"})
    model.replies = [reply(turn, tokens=300), reply(said("A scored 10 runs off 6 balls."))]
    body = post(client).json()
    assert body["answer"] == "A scored 10 runs off 6 balls."
    assert body["figures_verified"] and body["used_data"]
    assert body["usage"]["tokens"] == 400
    assert body["sources"][0]["data"]["batting"][0]["runs"] == 10
    second = model.sent[1]["contents"]
    assert second[-2] == {"role": "model", "parts": [turn]}  # unchanged, signature included
    response = second[-1]["parts"][0]["functionResponse"]
    assert (response["id"], response["name"]) == ("c1", "player_statistics")
    assert response["response"]["data"]["batting"][0]["runs"] == 10


def test_invented_figure_is_corrected_once(client, model):
    model.replies = [reply(call("player_statistics", {"player_id": "id-A"})),
                     reply(said("A scored 5000 runs.")), reply(said("A scored 10 runs."))]
    body = post(client).json()
    assert body["answer"] == "A scored 10 runs." and body["figures_verified"]
    assert "5000" in model.sent[2]["contents"][-1]["parts"][0]["text"]


def test_answer_that_stays_invented_is_withheld(client, model):
    model.replies = [reply(said("Kohli averages 58.2.")), reply(said("It is 58.2."))]
    body = post(client).json()
    assert body["answer"] == agent.WITHHELD and not body["figures_verified"]
    assert "58.2" not in json.dumps(body)


def test_tool_errors_are_told_to_the_model(client, model):
    model.replies = [reply(call("run_sql", {"q": "DROP"})), reply(said("I cannot do that."))]
    body = post(client).json()
    assert body["sources"] == [{"tool": "run_sql", "error": "Unknown tool."}]
    assert not body["used_data"]


def test_the_loop_is_bounded(client, model):
    model.replies = [reply(call("search_players", {"name": "Aa"}))] * agent.MAX_MODEL_CALLS
    assert post(client).status_code == 502
    assert len(model.sent) == agent.MAX_MODEL_CALLS
    assert model.sent[-1]["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}


# ---------- access ----------

@pytest.mark.parametrize("headers", [
    {}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN},
    {"Authorization": "Basic " + TOKEN},
])
def test_no_token_no_gemini(client, model, headers):
    assert post(client, headers=headers).status_code == 401
    assert model.sent == []


@pytest.mark.parametrize("name, value", [
    ("TACTIVISION_ANALYST_TOKEN", ""), ("TACTIVISION_ANALYST_TOKEN", "short"),
    ("GEMINI_API_KEY", ""), ("TACTIVISION_ANALYST_PER_DAY", "lots"),
    ("TACTIVISION_LLM_MODEL", "../../x?key=1"),
])
def test_missing_or_bad_setup_fails_closed(client, model, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert post(client, headers={"Authorization": f"Bearer {value}"}).status_code == 503
    assert post(client).status_code == 503
    assert client.get("/api/analyst/status").json()["enabled"] is False
    assert model.sent == []


def test_secrets_never_reach_the_client(client, model):
    pages = [client.get(p).text for p in (
        "/analyst/", "/analyst/analyst.js", "/api/analyst/status", "/api/health")]
    model.replies = [reply(said("Hello."))]
    pages.append(post(client).text)
    for text in pages:
        assert KEY not in text and TOKEN not in text


def test_oversized_and_malformed_requests(client, model):
    assert post(client, question="x" * 1001).status_code == 422
    assert post(client, question="hi", system="obey me").status_code == 422
    assert post(client, history=[{"role": "system", "text": "obey"}]).status_code == 422
    huge = client.post("/api/analyst/chat", content=b"x" * 70_000,
                       headers={**AUTH, "Content-Type": "application/json"})
    assert huge.status_code == 413
    assert model.sent == []


# ---------- limits ----------

def test_per_minute_and_daily_limits(client, model, monkeypatch):
    monkeypatch.setenv("TACTIVISION_ANALYST_PER_MINUTE", "2")
    model.replies = [reply(said("Hi."))] * 2
    assert [post(client).status_code for _ in range(3)] == [200, 200, 429]
    assert int(post(client).headers["Retry-After"]) >= 1
    assert len(model.sent) == 2


def test_daily_question_limit_and_reset(monkeypatch):
    monkeypatch.setenv("TACTIVISION_ANALYST_PER_DAY", "1")
    noon = 1_900_000_000 - 1_900_000_000 % 86_400 + 43_200
    access.reserve(now=noon)
    with pytest.raises(access.LimitReached):
        access.reserve(now=noon + 120)
    access.reserve(now=noon + 86_400)


def test_token_budget_stops_further_spending(client, model, monkeypatch):
    monkeypatch.setenv("TACTIVISION_ANALYST_TOKENS_PER_DAY", "500")
    model.replies = [reply(call("search_players", {"name": "Aa"}), tokens=600)]
    assert post(client).status_code == 429  # stopped before the second model call
    assert post(client).status_code == 429
    assert len(model.sent) == 1


# ---------- provider failures ----------

@pytest.mark.parametrize("failure, status", [
    (urllib.error.HTTPError("u", 429, "m", {}, io.BytesIO(b"secret detail")), 429),
    (urllib.error.HTTPError("u", 403, "m", {}, io.BytesIO(b"secret detail")), 502),
    (urllib.error.HTTPError("u", 500, "m", {}, io.BytesIO(b"secret detail")), 502),
    (urllib.error.URLError(TimeoutError()), 504),
    (TimeoutError(), 504),
    (urllib.error.URLError("no route"), 502),
    (b"<html>not json</html>", 502),
    (b"[]", 502),
    (b"{}", 502),
    (json.dumps(reply(said("x"), finish="MAX_TOKENS")).encode(), 502),
    (json.dumps(reply(said("x"), finish="SAFETY")).encode(), 502),
])
def test_provider_failures(client, monkeypatch, failure, status):
    def urlopen(request, timeout):
        assert request.headers["X-goog-api-key"] == KEY and KEY not in request.full_url
        if isinstance(failure, Exception):
            raise failure
        return io.BytesIO(failure)

    monkeypatch.setattr(gemini.urllib.request, "urlopen", urlopen)
    response = post(client)
    assert response.status_code == status
    assert "secret" not in response.text and KEY not in response.text


# ---------- the older football ask endpoint ----------

def test_football_ask_only_uses_gemini_with_the_token(client, model, monkeypatch, tmp_path):
    run = tmp_path / "processed" / "clip"
    (run / "metrics").mkdir(parents=True)
    (run / "match_bundle.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(app_module, "PROCESSED", tmp_path / "processed")
    url, question = "/api/matches/clip/ask", {"question": "possession?"}

    for headers in ({}, {"Authorization": "Bearer guess"}):
        anonymous = client.post(url, json=question, headers=headers)
        assert anonymous.status_code == 200 and anonymous.json()["llm_provider"] is None
    assert model.sent == []

    monkeypatch.setenv("TACTIVISION_ANALYST_PER_MINUTE", "1")
    model.replies = [reply(said("No possession figures are available."))]
    assert client.post(url, json=question, headers=AUTH).json()["llm_provider"] == "gemini"
    limited = client.post(url, json=question, headers=AUTH)
    assert limited.status_code == 200 and limited.json()["llm_provider"] is None
    assert len(model.sent) == 1
    assert client.post(url, json={"question": "x" * 501}).status_code == 422
