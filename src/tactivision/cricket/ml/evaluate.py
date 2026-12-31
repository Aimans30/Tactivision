"""Splits, baselines, calibration and metrics. No LightGBM here."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit, softmax
from sklearn.metrics import average_precision_score, roc_auc_score

from tactivision.cricket.ml.features import FEATURES, RUN_CLASSES

SPLITS = ("train", "tune", "calibrate", "test")
_EPS = 1e-12


def chronological_split(start_dates: np.ndarray, split: dict) -> dict[str, np.ndarray]:
    """Row masks by match start date, so a match can never straddle two splits."""
    bounds = [np.datetime64(split[k], "D") for k in ("train_end", "tune_end", "calibrate_end")]
    if not bounds[0] < bounds[1] < bounds[2]:
        raise ValueError("split dates must be strictly increasing")
    which = np.searchsorted(np.array(bounds), start_dates.astype("datetime64[D]"), side="right")
    masks = {name: which == index for index, name in enumerate(SPLITS)}
    empty = [name for name, mask in masks.items() if not mask.any()]
    if empty:
        raise ValueError(f"empty split(s): {', '.join(empty)}")
    return masks


# ---------- historical-frequency baselines ----------

def cells(X: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """Nested groupings, coarse to fine: overall, (innings, over), plus wickets down."""
    innings = X[:, FEATURES.index("innings_no")].astype(int) - 1
    over = np.clip(X[:, FEATURES.index("over_no")].astype(int), 0, 19)
    wickets = np.clip(X[:, FEATURES.index("wickets_down")].astype(int), 0, 9)
    return [
        (np.zeros(len(X), dtype=int), 1),
        (innings * 20 + over, 40),
        ((innings * 20 + over) * 10 + wickets, 400),
    ]


def fit_frequency(X: np.ndarray, labels: np.ndarray, classes: int, prior: float) -> list[np.ndarray]:
    """Class frequencies per cell, each level shrunk towards its parent."""
    counts = []
    for cell, size in cells(X):
        table = np.zeros((size, classes))
        np.add.at(table, (cell, labels.astype(int)), 1)
        counts.append(table)
    return shrink_tables(counts, prior)


def shrink_tables(counts: list[np.ndarray], prior: float) -> list[np.ndarray]:
    """Turn nested per-cell counts (coarse to fine) into shrunk probability tables."""
    smoothed = counts[0] + 1
    tables = [smoothed / smoothed.sum(axis=1, keepdims=True)]
    for level in counts[1:]:
        parent, size = tables[-1], len(level)
        parent_of = np.arange(size) // (size // len(parent)) if len(parent) > 1 else np.zeros(size, int)
        total = level.sum(axis=1, keepdims=True) + prior
        tables.append((level + prior * parent[parent_of]) / total)
    return tables


def predict_frequency(tables: list[np.ndarray], X: np.ndarray, level: int) -> np.ndarray:
    return tables[level][cells(X)[level][0]]


# ---------- calibration ----------

def fit_wicket_calibrator(probability: np.ndarray, label: np.ndarray) -> dict:
    """Platt scaling on the logit."""
    z = logit(np.clip(probability, _EPS, 1 - _EPS))

    def loss(params: np.ndarray) -> tuple[float, np.ndarray]:
        p = expit(params[0] * z + params[1])
        value = -np.mean(label * np.log(p + _EPS) + (1 - label) * np.log(1 - p + _EPS))
        error = p - label
        return value, np.array([np.mean(error * z), np.mean(error)])

    found = minimize(loss, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return {"slope": float(found.x[0]), "intercept": float(found.x[1])}


def apply_wicket_calibrator(params: dict, probability: np.ndarray) -> np.ndarray:
    z = logit(np.clip(probability, _EPS, 1 - _EPS))
    return expit(params["slope"] * z + params["intercept"])


def fit_runs_calibrator(probability: np.ndarray, label: np.ndarray) -> dict:
    """Temperature plus a per-class bias."""
    z = np.log(np.clip(probability, _EPS, 1))
    onehot = np.eye(RUN_CLASSES)[label.astype(int)]

    def loss(params: np.ndarray) -> tuple[float, np.ndarray]:
        scale, bias = params[0], params[1:]
        logits = scale * z + bias
        value = -np.mean(np.sum(onehot * log_softmax(logits, axis=1), axis=1))
        error = softmax(logits, axis=1) - onehot
        return value, np.concatenate([[np.mean(np.sum(error * z, axis=1))], error.mean(axis=0)])

    start = np.concatenate([[1.0], np.zeros(RUN_CLASSES)])
    found = minimize(loss, start, jac=True, method="L-BFGS-B")
    return {"scale": float(found.x[0]), "bias": [float(v) for v in found.x[1:]]}


def apply_runs_calibrator(params: dict, probability: np.ndarray) -> np.ndarray:
    z = np.log(np.clip(probability, _EPS, 1))
    return softmax(params["scale"] * z + np.array(params["bias"]), axis=1)


# ---------- metrics ----------

def reliability(probability: np.ndarray, label: np.ndarray, bins: int = 10) -> dict:
    """Equal-count bins of predicted probability against observed frequency."""
    order = np.argsort(probability, kind="stable")
    groups = np.array_split(order, bins)
    predicted = np.array([probability[g].mean() for g in groups])
    observed = np.array([label[g].mean() for g in groups])
    counts = np.array([len(g) for g in groups])
    return {
        "predicted": predicted.tolist(),
        "observed": observed.tolist(),
        "count": counts.tolist(),
        "expected_calibration_error": float(np.sum(counts * np.abs(predicted - observed)) / counts.sum()),
    }


def wicket_losses(probability: np.ndarray, label: np.ndarray) -> dict[str, np.ndarray]:
    """Per-delivery losses, for means and match-level bootstrap."""
    p = np.clip(probability, _EPS, 1 - _EPS)
    return {
        "log_loss": -(label * np.log(p) + (1 - label) * np.log(1 - p)),
        "brier": (probability - label) ** 2,
    }


def runs_losses(
    probability: np.ndarray, label: np.ndarray, runs: np.ndarray, class_values: np.ndarray
) -> dict[str, np.ndarray]:
    onehot = np.eye(RUN_CLASSES)[label.astype(int)]
    expected = probability @ class_values
    picked = np.clip(probability[np.arange(len(label)), label.astype(int)], _EPS, 1)
    return {
        "log_loss": -np.log(picked),
        "brier": np.sum((probability - onehot) ** 2, axis=1),
        "ranked_probability_score": np.sum(
            (np.cumsum(probability, axis=1) - np.cumsum(onehot, axis=1))[:, :-1] ** 2, axis=1
        ),
        "squared_error": (expected - runs) ** 2,
        "absolute_error": np.abs(expected - runs),
    }


def wicket_metrics(probability: np.ndarray, label: np.ndarray) -> dict:
    losses = wicket_losses(probability, label)
    return {
        **{name: float(v.mean()) for name, v in losses.items()},
        "roc_auc": float(roc_auc_score(label, probability)),
        "pr_auc": float(average_precision_score(label, probability)),
        "mean_predicted": float(probability.mean()),
        "observed_rate": float(label.mean()),
        "expected_calibration_error": reliability(probability, label)["expected_calibration_error"],
    }


def runs_metrics(
    probability: np.ndarray, label: np.ndarray, runs: np.ndarray, class_values: np.ndarray
) -> dict:
    losses = runs_losses(probability, label, runs, class_values)
    out = {name: float(v.mean()) for name, v in losses.items()}
    out["rmse"] = float(np.sqrt(out.pop("squared_error")))
    out["mae"] = out.pop("absolute_error")
    out["mean_predicted_runs"] = float((probability @ class_values).mean())
    out["observed_mean_runs"] = float(runs.mean())
    out["class_expected_calibration_error"] = {
        str(k): reliability(probability[:, k], (label == k).astype(float))[
            "expected_calibration_error"
        ]
        for k in range(RUN_CLASSES)
    }
    return out


def bootstrap_difference(
    model: np.ndarray, baseline: np.ndarray, match_id: np.ndarray, samples: int, seed: int
) -> dict:
    """95% interval for mean(model - baseline), resampling whole matches."""
    _, group = np.unique(match_id, return_inverse=True)
    sums = np.bincount(group, weights=model - baseline)
    counts = np.bincount(group).astype(float)
    rng = np.random.default_rng(seed)
    draws = np.empty(samples)
    for index in range(samples):
        pick = rng.integers(0, len(sums), len(sums))
        draws[index] = sums[pick].sum() / counts[pick].sum()
    return {
        "difference": float(sums.sum() / counts.sum()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
    }
