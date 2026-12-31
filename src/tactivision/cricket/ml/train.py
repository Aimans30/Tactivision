"""Train, calibrate and evaluate the delivery models, and write versioned artifacts.

Data use by split (all by match start date):
- train: fits LightGBM
- tune: early stopping only
- calibrate: fits the probability calibrators only
- test: evaluation only
Baselines come in two groups, all scored on the same test deliveries:
- frozen_*: frequency tables fitted on everything before the test period and never
  updated (the Milestone 2 baselines, kept for traceability; they see less history
  than the model);
- asof_*: updated through time under the same cutoff as the model's history features,
  see :mod:`tactivision.cricket.ml.baselines`.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import duckdb
import lightgbm as lgb
import matplotlib
import numpy as np

from tactivision.cricket import ATTRIBUTION, SCHEMA_VERSION, history
from tactivision.cricket.ml import baselines as bl
from tactivision.cricket.ml import evaluate as ev
from tactivision.cricket.ml import features as ft

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FROZEN = {
    "frozen_global_frequency": 0,
    "frozen_innings_over": 1,
    "frozen_innings_over_wickets": 2,
    "frozen_recent_innings_over_wickets": 2,
}
ASOF = {
    "asof_global_frequency": (0, None),
    "asof_innings_over": (1, None),
    "asof_innings_over_wickets": (2, None),
    "asof_recent_innings_over_wickets": (2, "recent_baseline_days"),
}
BASELINES = [*FROZEN, *ASOF, "asof_player_adjusted", "asof_player_adjusted_calibrated"]


def _asof_predictions(data: dict, masks: dict, labels, classes: int, config: dict) -> tuple:
    """As-of baselines on the test rows. The calibration rows are used only to give the
    player-adjusted baseline the same kind of calibrator the model gets."""
    X, test, calibrate = data["X"], masks["test"], masks["calibrate"]
    query = calibrate | test
    in_test = test[query]
    prior = config["history_prior_balls"]
    tables = {}
    for window in {w for _, w in ASOF.values()}:
        tables[window] = bl.rolling_frequency(
            X, labels, data["end_date"], X[query], data["start_date"][query], classes,
            config["baseline_prior_balls"], window_days=config[window] if window else None,
        )
    out = {name: tables[window][level][in_test] for name, (level, window) in ASOF.items()}

    history = {entity: counts[query] for entity, counts in data["history"].items()}
    adjusted = bl.player_adjusted(tables["recent_baseline_days"][2], history, classes, prior)
    out["asof_player_adjusted"] = adjusted[in_test]
    if classes == 2:
        fitted = ev.fit_wicket_calibrator(adjusted[~in_test, 1], labels[calibrate])
        positive = ev.apply_wicket_calibrator(fitted, adjusted[in_test, 1])
        out["asof_player_adjusted_calibrated"] = np.column_stack([1 - positive, positive])
    else:
        fitted = ev.fit_runs_calibrator(adjusted[~in_test], labels[calibrate])
        out["asof_player_adjusted_calibrated"] = ev.apply_runs_calibrator(
            fitted, adjusted[in_test]
        )
    return out, fitted


def _hash(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


def train_booster(X, y, X_tune, y_tune, config: dict, classes: int | None = None) -> lgb.Booster:
    settings = config["lightgbm"]
    params = {
        "objective": "binary" if classes is None else "multiclass",
        "metric": "binary_logloss" if classes is None else "multi_logloss",
        "learning_rate": settings["learning_rate"],
        "num_leaves": settings["num_leaves"],
        "min_data_in_leaf": settings["min_data_in_leaf"],
        "feature_fraction": settings["feature_fraction"],
        "lambda_l2": settings["lambda_l2"],
        "num_threads": settings["num_threads"],
        "seed": config["seed"],
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    if classes is not None:
        params["num_class"] = classes
    train = lgb.Dataset(X, label=y, feature_name=ft.FEATURES, free_raw_data=False)
    tune = lgb.Dataset(X_tune, label=y_tune, reference=train)
    return lgb.train(
        params,
        train,
        num_boost_round=settings["max_rounds"],
        valid_sets=[tune],
        callbacks=[lgb.early_stopping(settings["early_stopping_rounds"], verbose=False)],
    )


def class_balance(data: dict, masks: dict) -> dict:
    out = {}
    for name, mask in masks.items():
        counts = np.bincount(data["y_runs_class"][mask], minlength=ft.RUN_CLASSES)
        out[name] = {
            "matches": int(len(np.unique(data["match_id"][mask]))),
            "deliveries": int(mask.sum()),
            "first_date": str(data["start_date"][mask].min()),
            "last_date": str(data["start_date"][mask].max()),
            "wickets": int(data["y_wicket"][mask].sum()),
            "wicket_rate": float(data["y_wicket"][mask].mean()),
            "runs_class_share": (counts / counts.sum()).round(5).tolist(),
            "mean_runs": float(data["y_runs"][mask].mean()),
        }
    return out


def _shap(booster: lgb.Booster, X: np.ndarray, classes: int) -> np.ndarray:
    """Mean |SHAP value| per feature (LightGBM's exact TreeSHAP), on the raw score scale."""
    contributions = booster.predict(X, pred_contrib=True)
    contributions = contributions.reshape(len(X), classes, len(ft.FEATURES) + 1)
    return np.abs(contributions[:, :, :-1]).mean(axis=(0, 1))


def _plot_reliability(path: Path, curves: dict[str, dict], title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=130)
    top = max(max(max(c["predicted"]), max(c["observed"])) for c in curves.values()) * 1.1
    ax.plot([0, top], [0, top], color="0.6", linewidth=1, linestyle="--", label="perfect")
    for name, curve in curves.items():
        ax.plot(curve["predicted"], curve["observed"], marker="o", markersize=4, label=name)
    ax.set(xlabel="mean predicted probability", ylabel="observed frequency", title=title,
           xlim=(0, top), ylim=(0, top))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_shap(path: Path, importance: dict[str, float], title: str) -> None:
    names = list(importance)[:15][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=130)
    ax.barh(names, [importance[n] for n in names])
    ax.set(xlabel="mean |SHAP value| (raw score)", title=title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fit_calibrate_evaluate(data: dict, masks: dict, config: dict, log: Callable) -> tuple:
    X, test = data["X"], masks["test"]
    before_test = ~test
    recent = before_test & (
        data["start_date"]
        >= np.datetime64(config["split"]["calibrate_end"], "D") - config["recent_baseline_days"]
    )
    class_values = np.array(
        [
            data["y_runs"][masks["train"] & (data["y_runs_class"] == k)].mean()
            if (masks["train"] & (data["y_runs_class"] == k)).any() else float(k)
            for k in range(ft.RUN_CLASSES)
        ]
    )

    boosters, calibrators, results, curves = {}, {}, {}, {}
    baseline_calibrators = {}
    tasks = {"wicket": (data["y_wicket"], None), "runs": (data["y_runs_class"], ft.RUN_CLASSES)}
    for task, (labels, classes) in tasks.items():
        log(f"training {task} model")
        booster = train_booster(
            X[masks["train"]], labels[masks["train"]],
            X[masks["tune"]], labels[masks["tune"]], config, classes,
        )
        boosters[task] = booster
        raw_cal = booster.predict(X[masks["calibrate"]], num_iteration=booster.best_iteration)
        raw_test = booster.predict(X[test], num_iteration=booster.best_iteration)
        if task == "wicket":
            calibrators[task] = ev.fit_wicket_calibrator(raw_cal, labels[masks["calibrate"]])
            calibrated = ev.apply_wicket_calibrator(calibrators[task], raw_test)
        else:
            calibrators[task] = ev.fit_runs_calibrator(raw_cal, labels[masks["calibrate"]])
            calibrated = ev.apply_runs_calibrator(calibrators[task], raw_test)

        predictions = {}
        for name, level in FROZEN.items():
            rows = recent if "_recent_" in name else before_test
            tables = ev.fit_frequency(
                X[rows], labels[rows], classes or 2, config["baseline_prior_balls"]
            )
            predictions[name] = ev.predict_frequency(tables, X[test], level)
        updated, baseline_calibrators[task] = _asof_predictions(
            data, masks, labels, classes or 2, config
        )
        predictions |= updated
        if classes is None:
            predictions = {name: p[:, 1] for name, p in predictions.items()}
        predictions["lightgbm_raw"] = raw_test
        predictions["lightgbm_calibrated"] = calibrated

        y = labels[test]
        if task == "wicket":
            metrics = {n: ev.wicket_metrics(p, y) for n, p in predictions.items()}
            losses = {n: ev.wicket_losses(p, y) for n, p in predictions.items()}
            reference = metrics["asof_innings_over_wickets"]["brier"]
            for values in metrics.values():
                values["brier_skill_vs_asof_innings_over_wickets"] = 1 - values["brier"] / reference
        else:
            runs = data["y_runs"][test]
            metrics = {n: ev.runs_metrics(p, y, runs, class_values) for n, p in predictions.items()}
            losses = {
                n: ev.runs_losses(p, y, runs, class_values) for n, p in predictions.items()
            }

        compared = ["log_loss", "brier"] + (
            ["ranked_probability_score", "squared_error"] if task == "runs" else []
        )
        differences = {
            name: {
                metric: ev.bootstrap_difference(
                    losses["lightgbm_calibrated"][metric], losses[name][metric],
                    data["match_id"][test], config["bootstrap_samples"], config["seed"],
                )
                for metric in compared
            }
            for name in BASELINES
        }
        best = min(BASELINES, key=lambda n: metrics[n]["log_loss"])
        results[task] = {
            "best_iteration": booster.best_iteration,
            "metrics": metrics,
            "model_minus_baseline": differences,
            "strongest_baseline": best,
            "baseline_calibrator": baseline_calibrators[task],
            "beats_all_baselines": all(d["log_loss"]["ci_high"] < 0 for d in differences.values()),
        }
        by_slice = {}
        slices = {
            "first_innings": data["innings_no"][test] == 1,
            "chase": data["innings_no"][test] == 2,
            "international": X[test][:, ft.FEATURES.index("is_international")] == 1,
            "club": X[test][:, ft.FEATURES.index("is_international")] == 0,
        }
        for name, chosen in slices.items():
            if not chosen.any():
                continue
            by_slice[name] = {
                "deliveries": int(chosen.sum()),
                "model_log_loss": float(losses["lightgbm_calibrated"]["log_loss"][chosen].mean()),
                "strongest_baseline_log_loss": float(losses[best]["log_loss"][chosen].mean()),
            }
        results[task]["slices"] = by_slice

        if task == "wicket":
            curves[task] = {
                n: ev.reliability(predictions[n], y.astype(float))
                for n in ("lightgbm_raw", "lightgbm_calibrated", best)
            }
        else:
            for k in (0, 4, 6):
                curves[f"runs_{k}"] = {
                    n: ev.reliability(predictions[n][:, k], (y == k).astype(float))
                    for n in ("lightgbm_raw", "lightgbm_calibrated", best)
                }
    return boosters, calibrators, class_values, results, curves


def run(
    database: Path,
    config_path: Path,
    model_root: Path,
    report_root: Path,
    log: Callable[[str], None] = print,
) -> dict:
    config_text = config_path.read_text(encoding="utf-8")
    config = json.loads(config_text)

    con = duckdb.connect(str(database), read_only=True)
    source = con.execute(
        "SELECT source_sha256, ingested_at, matches_loaded FROM ingest_meta"
    ).fetchone()
    log("building features")
    ft.build_features(con, prior_balls=config["history_prior_balls"])
    total, eligible_rows = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE eligible) FROM delivery_features"
    ).fetchone()
    data = ft.fetch(con, "eligible")
    log("building as-of baseline history")
    data["history"] = bl.entity_history(con, "eligible")
    con.close()
    masks = ev.chronological_split(data["start_date"], config["split"])
    balance = class_balance(data, masks)

    feature_code = "".join(
        Path(module.__file__).read_text(encoding="utf-8") for module in (ft, history, bl, ev)
    )
    versions = {
        "dataset": {
            "source_sha256": source[0],
            "ingested_at": source[1],
            "schema_version": SCHEMA_VERSION,
            "matches_in_database": source[2],
            "mens_t20_deliveries": total,
            "eligible_deliveries": eligible_rows,
        },
        "features": {
            "version": ft.FEATURE_VERSION,
            "code_sha256": _hash(feature_code),
            "names": ft.FEATURES,
        },
        "config_sha256": _hash(config_text),
        "libraries": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
        },
    }
    run_id = f"{config['name']}-" + _hash(source[0], config_text, feature_code)

    boosters, calibrators, class_values, results, curves = _fit_calibrate_evaluate(
        data, masks, config, log
    )

    log("computing SHAP values")
    test_rows = np.flatnonzero(masks["test"])
    rng = np.random.default_rng(config["seed"])
    sample = rng.choice(
        test_rows, size=min(config["shap_sample_rows"], len(test_rows)), replace=False
    )
    shap = {}
    for task, classes in (("wicket", 1), ("runs", ft.RUN_CLASSES)):
        values = _shap(boosters[task], data["X"][sample], classes)
        order = np.argsort(values)[::-1]
        shap[task] = {ft.FEATURES[i]: float(values[i]) for i in order}

    model_dir = model_root / run_id
    model_dir.mkdir(parents=True, exist_ok=True)
    for task, booster in boosters.items():
        booster.save_model(str(model_dir / f"{task}.txt"), num_iteration=booster.best_iteration)
    bundle = {
        "run_id": run_id,
        "features": ft.FEATURES,
        "feature_version": ft.FEATURE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "history_prior_balls": config["history_prior_balls"],
        "class_values": class_values.tolist(),
        "calibrators": calibrators,
        "beats_all_baselines": {t: r["beats_all_baselines"] for t, r in results.items()},
    }
    (model_dir / "bundle.json").write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
    (model_root / "latest.txt").write_text(run_id + "\n", encoding="utf-8")

    report_dir = report_root / run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    for name, curve in curves.items():
        _plot_reliability(report_dir / f"reliability_{name}.png", curve, f"Test set: {name}")
    for task, importance in shap.items():
        _plot_shap(report_dir / f"shap_{task}.png", importance, f"{task} model: top features")

    report = {
        "run_id": run_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "attribution": ATTRIBUTION,
        "config": config,
        "versions": versions,
        "class_balance": balance,
        "class_values_runs": class_values.tolist(),
        "calibrators": calibrators,
        "results": results,
        "reliability": curves,
        "shap_mean_abs": shap,
    }
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
