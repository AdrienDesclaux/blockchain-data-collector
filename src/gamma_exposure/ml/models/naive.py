"""Naive baselines — deterministic rules, no fitting beyond threshold capture."""

from __future__ import annotations

import numpy as np


class PersistenceClassifier:
    """Predict the direction class from the sign of `ret_1` vs. a threshold.

    Threshold = 0.5 * std of fitted `ret_1`. Classes: 'up', 'flat', 'down'.
    """

    task = "classification"

    def __init__(self) -> None:
        self._thr: float = 0.0
        self._ret_idx: int = -1

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        if "ret_1" not in feature_names:
            raise ValueError("PersistenceClassifier requires a 'ret_1' feature")
        self._ret_idx = feature_names.index("ret_1")
        self._thr = 0.5 * float(np.nanstd(X[:, self._ret_idx]))

    def predict(self, X: np.ndarray) -> np.ndarray:
        r = X[:, self._ret_idx]
        return np.where(r > self._thr, "up", np.where(r < -self._thr, "down", "flat"))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = self.predict(X)
        classes = np.array(["down", "flat", "up"])
        proba = np.zeros((X.shape[0], 3), dtype=float)
        for i, p in enumerate(preds):
            proba[i, int(np.where(classes == p)[0][0])] = 1.0
        return proba


class GexSignHeuristic:
    """Positive total_gex -> predict 'flat' (mean-reversion); negative -> sign of ret_1."""

    task = "classification"

    def __init__(self) -> None:
        self._gex_idx = -1
        self._ret_idx = -1
        self._thr = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        if "total_gex" not in feature_names or "ret_1" not in feature_names:
            raise ValueError("GexSignHeuristic requires 'total_gex' and 'ret_1' features")
        self._gex_idx = feature_names.index("total_gex")
        self._ret_idx = feature_names.index("ret_1")
        self._thr = 0.5 * float(np.nanstd(X[:, self._ret_idx]))

    def predict(self, X: np.ndarray) -> np.ndarray:
        g = X[:, self._gex_idx]
        r = X[:, self._ret_idx]
        return np.where(
            g >= 0,
            "flat",
            np.where(r > self._thr, "up", np.where(r < -self._thr, "down", "flat")),
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = self.predict(X)
        classes = np.array(["down", "flat", "up"])
        proba = np.zeros((X.shape[0], 3), dtype=float)
        for i, p in enumerate(preds):
            proba[i, int(np.where(classes == p)[0][0])] = 1.0
        return proba


class MeanRegressor:
    """Regression baseline: predict the training mean of y."""

    task = "regression"

    def __init__(self) -> None:
        self._mu = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        self._mu = float(np.nanmean(y))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self._mu, dtype=float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
