"""LightGBM wrappers — classification and regression."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np


class GBMClassifier:
    task = "classification"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self._params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "class_weight": "balanced",
            "verbose": -1,
        }
        if params:
            self._params.update(params)
        self._model: lgb.LGBMClassifier | None = None
        self._feature_names: list[str] = []

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        self._feature_names = list(feature_names)
        self._model = lgb.LGBMClassifier(**self._params).fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None
        return self._model.predict_proba(X)

    def feature_importances(self) -> list[tuple[str, float]]:
        assert self._model is not None
        importances = self._model.booster_.feature_importance(importance_type="gain")
        return sorted(
            zip(self._feature_names, importances.tolist(), strict=True),
            key=lambda x: -x[1],
        )


class GBMRegressor:
    task = "regression"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self._params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "verbose": -1,
        }
        if params:
            self._params.update(params)
        self._model: lgb.LGBMRegressor | None = None
        self._feature_names: list[str] = []

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        self._feature_names = list(feature_names)
        self._model = lgb.LGBMRegressor(**self._params).fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def feature_importances(self) -> list[tuple[str, float]]:
        assert self._model is not None
        importances = self._model.booster_.feature_importance(importance_type="gain")
        return sorted(
            zip(self._feature_names, importances.tolist(), strict=True),
            key=lambda x: -x[1],
        )
