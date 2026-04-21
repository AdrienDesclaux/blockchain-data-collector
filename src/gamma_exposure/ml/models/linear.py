"""Ridge regression and logistic classification on standardized features."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


class LinearClassifier:
    task = "classification"

    def __init__(self, C: float = 1.0) -> None:
        self._C = C
        self._scaler: StandardScaler | None = None
        self._clf: LogisticRegression | None = None
        self._classes: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        del feature_names
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        self._clf = LogisticRegression(
            C=self._C, class_weight="balanced", max_iter=1000
        ).fit(Xs, y)
        self._classes = self._clf.classes_

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._scaler is not None and self._clf is not None
        return self._clf.predict(self._scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._scaler is not None and self._clf is not None
        return self._clf.predict_proba(self._scaler.transform(X))


class LinearRegressor:
    task = "regression"

    def __init__(self, alpha: float = 1.0) -> None:
        self._alpha = alpha
        self._scaler: StandardScaler | None = None
        self._reg: Ridge | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        del feature_names
        self._scaler = StandardScaler().fit(X)
        self._reg = Ridge(alpha=self._alpha).fit(self._scaler.transform(X), y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._scaler is not None and self._reg is not None
        return self._reg.predict(self._scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
