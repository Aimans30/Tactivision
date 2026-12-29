"""Train and evaluate the men's T20 delivery models."""

from __future__ import annotations

import argparse
from pathlib import Path

from tactivision.cricket.config import PROJECT_ROOT, db_path
from tactivision.cricket.ml.train import run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=db_path())
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "cricket_delivery_v1.json"
    )
    parser.add_argument("--models", type=Path, default=PROJECT_ROOT / "data" / "cricket" / "models")
    parser.add_argument("--reports", type=Path, default=PROJECT_ROOT / "docs" / "results")
    args = parser.parse_args()

    report = run(args.db, args.config, args.models, args.reports, log=lambda m: print(m, flush=True))
    print("run", report["run_id"])
    for task, result in report["results"].items():
        print(f"\n{task}: best_iteration={result['best_iteration']}")
        for name, values in result["metrics"].items():
            shown = {k: round(v, 5) for k, v in values.items() if isinstance(v, float)}
            print(f"  {name:28s} {shown}")
        for name, difference in result["model_minus_baseline"].items():
            loss = difference["log_loss"]
            print(f"  log-loss difference vs {name}: {loss['difference']:.5f} "
                  f"[{loss['ci_low']:.5f}, {loss['ci_high']:.5f}]")
        print(f"  beats all baselines: {result['beats_all_baselines']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
