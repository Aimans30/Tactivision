"""Temporal cutoffs, batch/single parity and reproducibility of the precomputed history."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from tactivision.cricket import history  # noqa: E402
from tactivision.cricket.ml import features as ft  # noqa: E402
from tactivision.cricket.ml.predict import Predictor  # noqa: E402
from test_cricket_model import _build, _features, _match, _matches, _row  # noqa: E402
from test_cricket_model import database, trained  # noqa: E402,F401


def _column(data: dict, name: str) -> np.ndarray:
    return data["X"][:, ft.FEATURES.index(name)]


def _brute_force(database: Path, player: str, who: str, before: str, amount: str) -> int:
    con = duckdb.connect(str(database), read_only=True)
    (value,) = con.execute(
        f"SELECT coalesce(sum({amount}), 0) FROM deliveries d JOIN matches m USING (match_id) "
        f"WHERE d.{who} = ? AND m.start_date < CAST(? AS DATE)",
        [player, before],
    ).fetchone()
    con.close()
    return int(value)


def test_history_counts_exactly_the_matches_dated_earlier(database):
    data = _features(database)
    con = duckdb.connect(str(database), read_only=True)
    keys = con.execute(
        "SELECT d.batter_id, d.bowler_id, m.start_date FROM deliveries d "
        "JOIN matches m USING (match_id) ORDER BY m.start_date, d.match_id, d.innings_no, d.seq"
    ).fetchall()
    con.close()
    assert len(keys) == len(data["X"])
    for index in range(0, len(keys), 37):
        batter, bowler, day = keys[index]
        assert _column(data, "batter_hist_balls")[index] == _brute_force(
            database, batter, "batter_id", str(day), "(d.wides = 0)::INT"
        )
        assert _column(data, "bowler_hist_balls")[index] == _brute_force(
            database, bowler, "bowler_id", str(day), "(d.wides = 0 AND d.noballs = 0)::INT"
        )


def test_matches_on_the_same_day_do_not_see_each_other(tmp_path):
    matches = {"a": _match("2024-01-01", 1), "b": _match("2024-01-02", 2),
               "c": _match("2024-01-02", 3)}
    data = _features(_build(tmp_path, matches))
    first = {m: dict(zip(ft.FEATURES, _row(data, m, 1, 1))) for m in "abc"}
    for name in ("batter_hist_balls", "bowler_hist_balls", "venue_hist_balls", "recent_rpb"):
        assert first["b"][name] == first["c"][name]
    assert first["b"]["venue_hist_balls"] == 60  # match "a" only


def test_one_at_a_time_and_whole_match_predictions_are_identical(trained, database):
    folder, (report, _) = trained
    predictor = Predictor(folder / "first" / report["run_id"])
    full = _features(database)
    con = duckdb.connect(str(database), read_only=True)
    batch = predictor.predict_match(con, "m15")
    assert len(batch["seq"]) == 60
    for index, (innings_no, seq) in enumerate(zip(batch["innings_no"], batch["seq"])):
        row = predictor.features_before(con, "m15", int(innings_no), int(seq))
        np.testing.assert_array_equal(row["X"][0], _row(full, "m15", innings_no, seq))
        single = predictor.predict_matrix(row["X"])
        assert single["wicket_probability"][0] == batch["wicket_probability"][index]
        np.testing.assert_array_equal(
            single["runs_probabilities"][0], batch["runs_probabilities"][index]
        )
    with pytest.raises(LookupError):
        predictor.predict_match(con, "nope")
    con.close()


def test_rebuilding_gives_the_same_history_and_features(tmp_path):
    builds = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        builds.append(_build(tmp_path / name, _matches()))
    for table in ("history_batter", "history_bowler", "history_venue", "history_league"):
        rows = []
        for database in builds:
            con = duckdb.connect(str(database), read_only=True)
            rows.append(con.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall())
            con.close()
        assert rows[0] == rows[1]
    np.testing.assert_array_equal(_features(builds[0])["X"], _features(builds[1])["X"])


def test_history_built_by_other_code_is_refused(tmp_path, monkeypatch):
    database = _build(tmp_path, {"a": _match("2024-01-01", 1)})
    monkeypatch.setattr(history, "code_hash", lambda: "something else")
    with pytest.raises(RuntimeError, match="rebuild"):
        _features(database)
