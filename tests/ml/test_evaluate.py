import numpy as np

from gamma_exposure.ml.evaluate import (
    aggregate_folds,
    classification_metrics,
    regression_metrics,
)


def test_classification_metrics_basic():
    y_true = np.array(["up", "down", "flat", "up", "down"])
    y_pred = np.array(["up", "down", "up", "up", "flat"])
    m = classification_metrics(y_true, y_pred, proba=None, classes=["down", "flat", "up"])
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["balanced_accuracy"] <= 1.0
    assert "macro_f1" in m
    assert "confusion_matrix" in m
    assert "signed_hit_rate" in m


def test_regression_metrics_basic():
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=100)
    y_pred = y_true + rng.normal(scale=0.1, size=100)
    m = regression_metrics(y_true, y_pred, y_baseline=np.full(100, y_true.mean()))
    assert m["rmse"] > 0
    assert m["mae"] > 0
    assert "r2_vs_baseline" in m
    assert "spearman" in m


def test_aggregate_folds_mean_std():
    per_fold = [
        {"accuracy": 0.5, "macro_f1": 0.4},
        {"accuracy": 0.6, "macro_f1": 0.5},
        {"accuracy": 0.55, "macro_f1": 0.45},
    ]
    agg = aggregate_folds(per_fold)
    assert abs(agg["accuracy"]["mean"] - 0.55) < 1e-9
    assert agg["accuracy"]["std"] > 0
    assert "macro_f1" in agg
