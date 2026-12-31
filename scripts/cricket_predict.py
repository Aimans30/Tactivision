"""Predict one recorded delivery using only what was known before it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from tactivision.cricket.config import PROJECT_ROOT, db_path
from tactivision.cricket.ml.predict import Predictor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True)
    parser.add_argument("--innings", type=int, required=True, choices=(1, 2))
    parser.add_argument("--seq", type=int, required=True, help="delivery number within the innings")
    parser.add_argument("--db", type=Path, default=db_path())
    parser.add_argument("--models", type=Path, default=PROJECT_ROOT / "data" / "cricket" / "models")
    args = parser.parse_args()

    run_id = (args.models / "latest.txt").read_text(encoding="utf-8").strip()
    con = duckdb.connect(str(args.db), read_only=True)
    result = Predictor(args.models / run_id).predict_delivery(
        con, args.match, args.innings, args.seq
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
