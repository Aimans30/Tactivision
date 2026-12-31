"""Leakage, chronological splits, reproducibility and inference for the delivery models."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import duckdb
import numpy as np
import pytest
from cricket_fixtures import write_archive

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from tactivision.cricket.ingest import ingest_archive  # noqa: E402
from tactivision.cricket.ml import evaluate as ev  # noqa: E402
from tactivision.cricket.ml import features as ft  # noqa: E402
from tactivision.cricket.ml.predict import Predictor  # noqa: E402
from tactivision.cricket.ml.train import BASELINES, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BATTERS = [["A1", "A2", "A3", "A4"], ["B1", "B2", "B3", "B4"]]
BOWLERS = [["A5", "A6"], ["B5", "B6"]]


def _match(date: str, seed: int, *, balls: int = 30) -> dict:
    """A short synthetic T20 with random outcomes, including extras and wickets."""
    rng = np.random.default_rng(seed)
    innings = []
    for number, team in enumerate(("Reds", "Blues")):
        striker, partner, following = BATTERS[number][0], BATTERS[number][1], 2
        deliveries = []
        for index in range(balls):
            ball = {
                "batter": striker,
                "non_striker": partner,
                "bowler": BOWLERS[1 - number][(index // 6) % 2],
            }
            runs = int(rng.choice([0, 1, 2, 4, 6]))
            extras = {}
            draw = rng.random()
            if draw < 0.08:
                runs, extras = 0, {"wides": 1}
            elif draw < 0.12:
                extras = {"noballs": 1}
            ball["runs"] = {"batter": runs, "extras": sum(extras.values()),
                            "total": runs + sum(extras.values())}
            if extras:
                ball["extras"] = extras
            if not extras and following < 4 and rng.random() < 0.1:
                ball["wickets"] = [{"kind": "bowled", "player_out": striker}]
                striker, following = BATTERS[number][following], following + 1
            deliveries.append(ball)
        overs = [
            {"over": i // 6, "deliveries": deliveries[i : i + 6]} for i in range(0, balls, 6)
        ]
        innings.append({"team": team, "overs": overs})
    names = [n for group in BATTERS + BOWLERS for n in group]
    return {
        "meta": {"data_version": "1.3.0"},
        "info": {
            "balls_per_over": 6, "overs": 20, "dates": [date], "gender": "male",
            "match_type": "T20", "team_type": "club", "teams": ["Reds", "Blues"],
            "venue": "Ground", "outcome": {"winner": "Reds", "by": {"runs": 1}},
            "registry": {"people": {n: f"id-{n}" for n in names}},
        },
        "innings": innings,
    }


def _matches() -> dict[str, dict]:
    days = [f"2024-{month:02d}-{day:02d}" for month in (1, 3, 5, 7, 9, 11) for day in (1, 8)]
    days += ["2025-02-01", "2025-03-01", "2025-08-01", "2025-09-01", "2026-02-01", "2026-03-01"]
    return {f"m{i:02d}": _match(day, i) for i, day in enumerate(days)}


def _build(folder: Path, matches: dict) -> Path:
    archive = write_archive(folder / "a.zip", matches)
    result = ingest_archive(archive, folder / "db.duckdb")
    assert result["failures"] == []
    return folder / "db.duckdb"


def _features(database: Path) -> dict:
    con = duckdb.connect(str(database), read_only=True)
    ft.build_features(con, prior_balls=120)
    data = ft.fetch(con)
    con.close()
    return data


def _row(data: dict, match_id: str, innings_no: int, seq: int) -> np.ndarray:
    chosen = (
        (data["match_id"] == match_id) & (data["innings_no"] == innings_no) & (data["seq"] == seq)
    )
    assert chosen.sum() == 1
    return data["X"][chosen][0]


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build(tmp_path_factory.mktemp("model"), _matches())


def test_outcomes_from_this_delivery_onwards_never_change_its_features(database, tmp_path):
    matches = _matches()
    changed = copy.deepcopy(matches)
    target, seq = "m13", 9
    second = changed[target]["innings"][1]["overs"]
    flat = [ball for over in second for ball in over["deliveries"]]
    for ball in flat[seq - 1 :]:
        ball["runs"] = {"batter": 6, "extras": 5, "total": 11}
        ball["extras"] = {"wides": 5}
        ball["wickets"] = [{"kind": "run out", "player_out": ball["batter"]}]
    # Everything in later matches, and another match on the same day, changes too.
    for name, match in changed.items():
        if name > target:
            for innings in match["innings"]:
                for over in innings["overs"]:
                    for ball in over["deliveries"]:
                        ball["runs"] = {"batter": 6, "extras": 0, "total": 6}
                        ball.pop("extras", None)
    same_day = copy.deepcopy(matches[target])
    same_day["info"]["venue"] = "Ground"
    changed["m99"] = same_day

    before = _features(database)
    after = _features(_build(tmp_path, changed))
    for innings_no, position in [(1, 1), (1, 20), (2, 1), (2, seq)]:
        np.testing.assert_array_equal(
            _row(before, target, innings_no, position), _row(after, target, innings_no, position)
        )
    # Sanity: the edit is visible to deliveries that come after it.
    assert not np.array_equal(
        _row(before, target, 2, seq + 1), _row(after, target, 2, seq + 1), equal_nan=True
    )


def test_state_features_match_a_hand_count(database):
    data = _features(database)
    first = dict(zip(ft.FEATURES, _row(data, "m00", 1, 1)))
    assert first["score"] == 0 and first["wickets_down"] == 0 and first["balls_remaining"] == 120
    assert np.isnan(first["target"]) and first["batter_hist_balls"] == 0
    deliveries = [
        ball for over in _matches()["m00"]["innings"][0]["overs"] for ball in over["deliveries"]
    ]
    tenth = dict(zip(ft.FEATURES, _row(data, "m00", 1, 10)))
    assert tenth["score"] == sum(b["runs"]["total"] for b in deliveries[:9])
    assert tenth["runs_last6"] == sum(b["runs"]["total"] for b in deliveries[3:9])
    assert tenth["wickets_down"] == sum("wickets" in b for b in deliveries[:9])
    chase = dict(zip(ft.FEATURES, _row(data, "m00", 2, 1)))
    assert chase["target"] == sum(b["runs"]["total"] for b in deliveries) + 1
    later = dict(zip(ft.FEATURES, _row(data, "m02", 1, 1)))
    assert later["batter_hist_balls"] > 0


def test_split_is_chronological_and_keeps_matches_whole(database):
    data = _features(database)
    split = {"train_end": "2025-01-01", "tune_end": "2025-07-01", "calibrate_end": "2026-01-01"}
    masks = ev.chronological_split(data["start_date"], split)
    assert sum(mask.astype(int) for mask in masks.values()).tolist() == [1] * len(data["X"])
    owners = [set(data["match_id"][masks[name]]) for name in ev.SPLITS]
    assert sum(len(o) for o in owners) == len(set(data["match_id"]))
    for earlier, later in zip(ev.SPLITS, ev.SPLITS[1:]):
        assert data["start_date"][masks[earlier]].max() < data["start_date"][masks[later]].min()
    with pytest.raises(ValueError):
        ev.chronological_split(data["start_date"], {**split, "tune_end": "2024-01-01"})


def test_calibrators_recover_a_known_distortion():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.01, 0.4, 100_000)
    label = (rng.random(truth.size) < truth).astype(float)
    distorted = np.clip(truth * 1.8, 0, 0.99)
    fixed = ev.apply_wicket_calibrator(ev.fit_wicket_calibrator(distorted, label), distorted)
    assert abs(fixed.mean() - label.mean()) < 0.002


@pytest.fixture(scope="module")
def trained(database, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    folder = tmp_path_factory.mktemp("runs")
    config = json.loads((ROOT / "configs" / "cricket_delivery_v1.json").read_text())
    config["lightgbm"] |= {"min_data_in_leaf": 20, "max_rounds": 30, "early_stopping_rounds": 10}
    config |= {"bootstrap_samples": 50, "shap_sample_rows": 50}
    config_path = folder / "config.json"
    config_path.write_text(json.dumps(config))
    reports = [
        run(database, config_path, folder / name, folder / f"{name}-report", log=lambda _: None)
        for name in ("first", "second")
    ]
    return folder, reports


def test_training_is_reproducible(trained):
    folder, (first, second) = trained
    assert first["run_id"] == second["run_id"]
    for key in ("results", "calibrators", "shap_mean_abs", "class_balance"):
        assert first[key] == second[key]


def test_report_records_versions_and_verdict(trained):
    folder, (report, _) = trained
    assert len(report["versions"]["dataset"]["source_sha256"]) == 64
    assert report["versions"]["features"]["names"] == ft.FEATURES
    for task in ("wicket", "runs"):
        assert isinstance(report["results"][task]["beats_all_baselines"], bool)
        assert set(report["results"][task]["model_minus_baseline"]) == set(BASELINES)
    written = folder / "first-report" / report["run_id"]
    assert {"metrics.json", "reliability_wicket.png", "shap_runs.png"} <= {
        p.name for p in written.iterdir()
    }


def test_inference_uses_only_the_past_and_matches_training_features(trained, database):
    folder, (report, _) = trained
    predictor = Predictor(folder / "first" / report["run_id"])
    full = _features(database)
    con = duckdb.connect(str(database), read_only=True)
    for innings_no, seq in [(1, 1), (1, 17), (2, 9)]:
        row = predictor.features_before(con, "m13", innings_no, seq)
        np.testing.assert_array_equal(row["X"][0], _row(full, "m13", innings_no, seq))
    out = predictor.predict_delivery(con, "m13", 2, 9)
    assert 0 < out["wicket_probability"] < 1
    assert sum(out["runs_probabilities"].values()) == pytest.approx(1.0)
    upcoming = {"over_no": 5, "batter_id": "id-B1", "non_striker_id": "id-B2",
                "bowler_id": "id-A5"}
    beyond = predictor.predict_delivery(con, "m13", 2, 31, upcoming)
    assert 0 < beyond["wicket_probability"] < 1
    with pytest.raises(LookupError):
        predictor.predict_delivery(con, "m13", 2, 31)
    with pytest.raises(ValueError):
        predictor.predict_matrix(np.zeros((1, 3), dtype=np.float32))
    con.close()
