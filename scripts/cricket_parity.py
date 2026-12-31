"""Compare the current delivery features and predictions with an earlier commit's code.

``--ref`` defaults to the Milestone 2 commit, whose features rebuild all history on every
call. Its feature table is built once, over every delivery, and then used as the reference:
the current table must match it, and ``--sample`` single-delivery predictions must match
the same model run on the reference rows. The database must contain the history tables.

Use this to check a change that should not alter any value. It only works while the
database schema is one the reference code can read.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import duckdb
import numpy as np

from tactivision.cricket.config import PROJECT_ROOT, db_path
from tactivision.cricket.ml import features as new_ft
from tactivision.cricket.ml.predict import Predictor

M2_COMMIT = "53e39af"


def _load(ref: str, path: str, name: str):
    source = subprocess.run(
        ["git", "show", f"{ref}:{path}"], cwd=PROJECT_ROOT, check=True,
        capture_output=True, encoding="utf-8",
    ).stdout
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, f"{ref}:{path}", "exec"), module.__dict__)
    return module


def reference_table(ref: str, database: Path, prior: float) -> tuple[dict, float]:
    """Every delivery's features as computed by the code at ``ref``, and the build time."""
    module = _load(ref, "src/tactivision/cricket/ml/features.py", "reference_features")
    return _build(module, database, prior)


def _build(module, database: Path, prior: float) -> tuple[dict, float]:
    con = duckdb.connect(str(database), read_only=True)
    con.execute("SET enable_progress_bar = false")
    start = time.perf_counter()
    module.build_features(con, prior_balls=prior)
    data = module.fetch(con)
    seconds = time.perf_counter() - start
    con.close()
    return data, seconds


def fixed_sample(con: duckdb.DuckDBPyConnection, matches: int = 8) -> list[tuple]:
    """A deterministic spread of deliveries: matches picked by a hash of their id."""
    chosen = con.execute(
        """
        SELECT match_id FROM matches
        WHERE gender = 'male' AND match_type IN ('T20', 'IT20') AND balls_per_over = 6
          AND start_date >= DATE '2026-01-01'
          AND match_id IN (SELECT match_id FROM innings WHERE innings_no = 2 AND NOT super_over)
        ORDER BY md5(match_id) LIMIT ?
        """,
        [matches],
    ).fetchall()
    sample = []
    for (match_id,) in chosen:
        for innings_no, fraction in ((1, 0.0), (1, 0.5), (2, 1.0)):
            (seq,) = con.execute(
                "SELECT CAST(1 + floor((max(seq) - 1) * ?) AS INTEGER) FROM deliveries "
                "WHERE match_id = ? AND innings_no = ?",
                [fraction, match_id, innings_no],
            ).fetchone()
            sample.append((match_id, innings_no, seq))
    return sample


def _predict_singly(predictor: Predictor, database: Path, sample: list[tuple]) -> tuple:
    """Each delivery alone, on a fresh connection, as the command-line tool works."""
    rows, outputs, seconds = [], [], []
    for match_id, innings_no, seq in sample:
        start = time.perf_counter()
        con = duckdb.connect(str(database), read_only=True)
        con.execute("SET enable_progress_bar = false")
        row = predictor.features_before(con, match_id, innings_no, seq)
        out = predictor.predict_matrix(row["X"])
        con.close()
        seconds.append(time.perf_counter() - start)
        rows.append(row["X"][0])
        outputs.append(_flat(out, 0))
    return rows, outputs, seconds


def _flat(out: dict, row: int) -> np.ndarray:
    return np.concatenate([[out["wicket_probability"][row]], out["runs_probabilities"][row]])


def _latency(seconds: list[float]) -> dict:
    return {
        "deliveries": len(seconds),
        "median_seconds": float(np.median(seconds)),
        "p95_seconds": float(np.quantile(seconds, 0.95)),
        "max_seconds": float(max(seconds)),
        "predictions_per_second": len(seconds) / sum(seconds),
    }


def compare_tables(old: dict, new: dict) -> dict:
    out = {"reference_rows": len(old["X"]), "current_rows": len(new["X"])}
    keys = ("match_id", "innings_no", "seq")
    if len(old["X"]) != len(new["X"]) or not all(np.array_equal(old[k], new[k]) for k in keys):
        return out | {"keys_identical": False}
    same = (old["X"] == new["X"]) | (np.isnan(old["X"]) & np.isnan(new["X"]))
    rows = ~same.all(axis=1)
    return out | {
        "keys_identical": True,
        "rows_with_any_difference": int(rows.sum()),
        "differences_by_feature": {
            f: int(n) for f, n in zip(new_ft.FEATURES, (~same).sum(axis=0)) if n
        },
        "labels_identical": all(
            np.array_equal(old[k], new[k]) for k in ("y_wicket", "y_runs_class", "y_runs")
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=db_path())
    parser.add_argument("--models", type=Path, default=PROJECT_ROOT / "data" / "cricket" / "models")
    parser.add_argument("--run", help="model run id (default: latest)")
    parser.add_argument("--ref", default=M2_COMMIT)
    parser.add_argument("--sample", type=int, default=8, help="matches in the fixed sample")
    parser.add_argument("--out", type=Path, help="write the comparison as JSON")
    args = parser.parse_args()

    run_id = args.run or (args.models / "latest.txt").read_text(encoding="utf-8").strip()
    predictor = Predictor(args.models / run_id)
    prior = predictor.bundle["history_prior_balls"]

    con = duckdb.connect(str(args.db), read_only=True)
    sample = fixed_sample(con, args.sample)
    con.close()

    old, old_seconds = reference_table(args.ref, args.db, prior)
    new, new_seconds = _build(new_ft, args.db, prior)
    report = {
        "model": run_id,
        "reference_commit": args.ref,
        "all_deliveries": compare_tables(old, new)
        | {"reference_build_seconds": old_seconds, "current_build_seconds": new_seconds},
    }
    print(json.dumps(report["all_deliveries"], indent=1), flush=True)

    position = {
        (m, int(i), int(n)): row
        for row, (m, i, n) in enumerate(zip(old["match_id"], old["innings_no"], old["seq"]))
    }
    reference_X = old["X"][[position[s] for s in sample]]
    expected = predictor.predict_matrix(reference_X)

    rows, outputs, seconds = _predict_singly(predictor, args.db, sample)
    differences = np.abs(
        np.array(outputs) - np.array([_flat(expected, i) for i in range(len(sample))])
    )
    report["sample"] = {
        "deliveries": [list(s) for s in sample],
        "feature_rows_different": int(
            sum(not np.array_equal(a, b, equal_nan=True) for a, b in zip(rows, reference_X))
        ),
        "compared_values": int(differences.size),
        "tolerance": 0.0,
        "values_different": int((differences > 0).sum()),
        "max_probability_difference": float(differences.max()),
        "latency": _latency(seconds),
    }

    # Whole-match batch: one pass per match, compared with the one-at-a-time results.
    con = duckdb.connect(str(args.db), read_only=True)
    con.execute("SET enable_progress_bar = false")
    seconds, predicted, largest = 0.0, 0, 0.0
    for match_id in dict.fromkeys(s[0] for s in sample):
        start = time.perf_counter()
        batch = predictor.predict_match(con, match_id)
        seconds += time.perf_counter() - start
        predicted += len(batch["seq"])
        for (m, innings_no, seq), single in zip(sample, outputs):
            if m != match_id:
                continue
            at = np.flatnonzero((batch["innings_no"] == innings_no) & (batch["seq"] == seq))[0]
            together = np.concatenate(
                [[batch["wicket_probability"][at]], batch["runs_probabilities"][at]]
            )
            largest = max(largest, float(np.abs(together - single).max()))
    con.close()
    report["sample"]["batch"] = {
        "predictions": predicted,
        "seconds": seconds,
        "predictions_per_second": predicted / seconds,
        "max_difference_from_single": largest,
    }

    print(json.dumps({k: v for k, v in report["sample"].items() if k != "deliveries"}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
