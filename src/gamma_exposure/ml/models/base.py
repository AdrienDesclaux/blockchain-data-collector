"""Shared model protocol. All models (naive, linear, gbm) conform to this."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Model(Protocol):
    task: str

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...
