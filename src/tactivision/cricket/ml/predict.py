"""Predict one delivery from what was known before it was bowled."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np

from tactivision.cricket import SCHEMA_VERSION
from tactivision.cricket.ml import evaluate as ev
from tactivision.cricket.ml import features as ft

_UPCOMING = ("over_no", "batter_id", "non_striker_id", "bowler_id")


class Predictor:
    def __init__(self, model_dir: Path | str) -> None:
        model_dir = Path(model_dir)
        self.bundle = json.loads((model_dir / "bundle.json").read_text(encoding="utf-8"))
        if (
            self.bundle["features"] != ft.FEATURES
            or self.bundle["feature_version"] != ft.FEATURE_VERSION
            or self.bundle["schema_version"] != SCHEMA_VERSION
        ):
            raise ValueError("model was trained with different features or data schema; retrain")
        self.boosters = {
            task: lgb.Booster(model_file=str(model_dir / f"{task}.txt"))
            for task in ("wicket", "runs")
        }

    def predict_matrix(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if X.ndim != 2 or X.shape[1] != len(ft.FEATURES):
            raise ValueError(f"expected shape (rows, {len(ft.FEATURES)})")
        calibrators = self.bundle["calibrators"]
        wicket = ev.apply_wicket_calibrator(
            calibrators["wicket"], self.boosters["wicket"].predict(X)
        )
        runs = ev.apply_runs_calibrator(calibrators["runs"], self.boosters["runs"].predict(X))
        return {
            "wicket_probability": wicket,
            "runs_probabilities": runs,
            "expected_runs": runs @ np.array(self.bundle["class_values"]),
        }

    def features_before(
        self,
        con: duckdb.DuckDBPyConnection,
        match_id: str,
        innings_no: int,
        seq: int,
        upcoming: dict | None = None,
    ) -> dict:
        """Features for delivery ``seq``, computed from this match's data up to that point.

        Earlier matches come from the precomputed history tables.

        ``upcoming`` (over_no, batter_id, non_striker_id, bowler_id) describes a delivery that
        has not been recorded yet.
        """
        found = con.execute(
            "SELECT over_no, batter_id, non_striker_id, bowler_id FROM deliveries "
            "WHERE match_id = ? AND innings_no = ? AND seq = ?",
            [match_id, innings_no, seq],
        ).fetchone()
        if upcoming is None:
            if found is None:
                raise LookupError("no such delivery; pass `upcoming` for an unbowled one")
            upcoming = dict(zip(_UPCOMING, found))

        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE known_deliveries AS
            SELECT * FROM deliveries
            WHERE match_id = ? AND NOT (innings_no > ? OR (innings_no = ? AND seq >= ?))
            """,
            [match_id, innings_no, innings_no, seq],
        )
        # The delivery being predicted carries identities only; every outcome is zero.
        con.execute(
            """
            INSERT INTO known_deliveries BY NAME
            SELECT ? AS match_id, ? AS innings_no, ? AS over_no, ? AS seq,
                   ? AS batter_id, ? AS non_striker_id, ? AS bowler_id,
                   0 AS runs_batter, 0 AS runs_extras, 0 AS runs_total, FALSE AS non_boundary,
                   0 AS wides, 0 AS noballs, 0 AS byes, 0 AS legbyes, 0 AS penalty
            """,
            [match_id, innings_no, upcoming["over_no"], seq, upcoming["batter_id"],
             upcoming["non_striker_id"], upcoming["bowler_id"]],
        )
        con.execute(
            "CREATE OR REPLACE TEMP TABLE known_wickets AS SELECT * FROM wickets "
            "WHERE match_id = ? AND NOT (innings_no > ? OR (innings_no = ? AND seq >= ?))",
            [match_id, innings_no, innings_no, seq],
        )
        ft.build_features(
            con, prior_balls=self.bundle["history_prior_balls"],
            deliveries="known_deliveries", wickets="known_wickets",
        )
        row = ft.fetch(
            con, "match_id = ? AND innings_no = ? AND seq = ?", [match_id, innings_no, seq]
        )
        if len(row["X"]) != 1:
            raise LookupError("delivery is not in the men's T20 population")
        return row

    def predict_match(self, con: duckdb.DuckDBPyConnection, match_id: str) -> dict:
        """Predictions for every recorded delivery of one match, in one pass.

        Each row still sees only what preceded it, so it equals ``predict_delivery``.
        """
        for name in ("deliveries", "wickets"):
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE known_{name} AS "
                f"SELECT * FROM {name} WHERE match_id = ?",
                [match_id],
            )
        ft.build_features(
            con, prior_balls=self.bundle["history_prior_balls"],
            deliveries="known_deliveries", wickets="known_wickets",
        )
        rows = ft.fetch(con)
        if not len(rows["X"]):
            raise LookupError("match is not in the men's T20 population")
        return {"innings_no": rows["innings_no"], "seq": rows["seq"],
                **self.predict_matrix(rows["X"])}

    def predict_delivery(
        self,
        con: duckdb.DuckDBPyConnection,
        match_id: str,
        innings_no: int,
        seq: int,
        upcoming: dict | None = None,
    ) -> dict:
        row = self.features_before(con, match_id, innings_no, seq, upcoming)
        out = self.predict_matrix(row["X"])
        return {
            "model": self.bundle["run_id"],
            "wicket_probability": float(out["wicket_probability"][0]),
            "runs_probabilities": {
                ("6+" if k == ft.RUN_CLASSES - 1 else str(k)): float(p)
                for k, p in enumerate(out["runs_probabilities"][0])
            },
            "expected_runs": float(out["expected_runs"][0]),
        }
