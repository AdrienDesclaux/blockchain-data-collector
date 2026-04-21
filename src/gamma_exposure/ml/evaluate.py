"""Metrics for classification and regression targets + cross-fold aggregation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    proba: np.ndarray | None,
    classes: list[str],
) -> dict[str, Any]:
    """Works for both 3-class direction and binary touch targets.

    `classes` is the ordered label set (e.g. ['down','flat','up'] or ['0','1']).
    """
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "confusion_matrix": cm,
        "classes": list(classes),
    }
    if set(classes) == {"down", "flat", "up"}:
        mask = (y_pred == "up") | (y_pred == "down")
        if mask.any():
            out["signed_hit_rate"] = float(np.mean(y_pred[mask] == y_true[mask]))
        else:
            out["signed_hit_rate"] = float("nan")
    if len(classes) == 2 and proba is not None:
        positive = classes[-1]
        y_bin = (y_true == positive).astype(int)
        p_pos = proba[:, list(classes).index(positive)]
        try:
            out["auc_roc"] = float(roc_auc_score(y_bin, p_pos))
            out["auc_pr"] = float(average_precision_score(y_bin, p_pos))
            out["brier"] = float(brier_score_loss(y_bin, p_pos))
        except ValueError:
            out["auc_roc"] = float("nan")
            out["auc_pr"] = float("nan")
            out["brier"] = float("nan")
    return out


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, *, y_baseline: np.ndarray
) -> dict[str, Any]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_base = float(np.sum((y_true - y_baseline) ** 2))
    r2 = 1.0 - ss_res / ss_base if ss_base > 0 else float("nan")
    sp = spearmanr(y_true, y_pred)
    return {
        "rmse": rmse,
        "mae": mae,
        "r2_vs_baseline": r2,
        "spearman": float(sp.statistic if hasattr(sp, "statistic") else sp[0]),
    }


def aggregate_folds(per_fold: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean +/- std across folds, keeping only numeric scalar metrics."""
    keys: set[str] = set()
    for m in per_fold:
        keys.update(k for k, v in m.items() if isinstance(v, (int, float)))
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array(
            [m[k] for m in per_fold if k in m and isinstance(m[k], (int, float))],
            dtype=float,
        )
        if vals.size == 0 or np.all(np.isnan(vals)):
            out[k] = {"mean": float("nan"), "std": float("nan")}
        else:
            out[k] = {
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals, ddof=1)) if vals.size > 1 else 0.0,
            }
    return out
