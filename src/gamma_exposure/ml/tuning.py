"""Optuna nested-CV hyperparameter search for LightGBM.

The outer loop lives in `backtest.run_backtest`; this module only runs the
inner walk-forward CV on a given (X, y) block and returns the best HP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import optuna
from optuna.pruners import MedianPruner

from gamma_exposure.ml.models.gbm import GBMClassifier, GBMRegressor
from gamma_exposure.ml.splits import walk_forward_purged

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest(trial: optuna.Trial, name: str, spec: dict[str, Any]) -> Any:
    t = spec["type"]
    low, high = spec["low"], spec["high"]
    if t == "uniform":
        return trial.suggest_float(name, low, high)
    if t == "log_uniform":
        return trial.suggest_float(name, low, high, log=True)
    if t == "int":
        return trial.suggest_int(name, int(low), int(high))
    if t == "int_log":
        return trial.suggest_int(name, int(low), int(high), log=True)
    raise ValueError(f"unknown search type {t!r}")


def _score_fold(model_factory, X_tr, y_tr, X_val, y_val, feature_names, task: str) -> float:
    model = model_factory()
    model.fit(X_tr, y_tr, feature_names=feature_names)
    if task == "classification":
        from sklearn.metrics import f1_score

        y_hat = model.predict(X_val)
        labels = np.unique(np.concatenate([y_tr, y_val])).tolist()
        return float(f1_score(y_val, y_hat, labels=labels, average="macro", zero_division=0))
    y_hat = model.predict(X_val)
    ss_res = float(np.sum((y_val - y_hat) ** 2))
    ss_tot = float(np.sum((y_val - np.mean(y_val)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def tune_lightgbm(
    *,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    task: Literal["classification", "regression"],
    search_space: dict[str, dict[str, Any]],
    n_trials: int,
    timeout_seconds: int,
    inner_folds: int,
    embargo_bars: int,
    horizon_bars: int,
    min_train_bars: int,
    study_path: Path | None,
) -> dict[str, Any]:
    folds = walk_forward_purged(
        n_samples=X.shape[0],
        n_folds=inner_folds,
        embargo_bars=embargo_bars,
        horizon_bars=horizon_bars,
        min_train_bars=min_train_bars,
    )
    if not folds:
        raise ValueError("inner CV produced zero folds — increase n_samples or lower min_train_bars")

    def objective(trial: optuna.Trial) -> float:
        params = {name: _suggest(trial, name, spec) for name, spec in search_space.items()}
        params["verbose"] = -1

        scores: list[float] = []
        for i, f in enumerate(folds):
            X_tr, y_tr = X[f.train_idx], y[f.train_idx]
            X_val, y_val = X[f.test_idx], y[f.test_idx]
            if task == "classification" and len(np.unique(y_tr)) < 2:
                continue

            def factory() -> Any:
                return (
                    GBMClassifier(params=params)
                    if task == "classification"
                    else GBMRegressor(params=params)
                )

            scores.append(_score_fold(factory, X_tr, y_tr, X_val, y_val, feature_names, task))
            trial.report(float(np.mean(scores)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores)) if scores else float("nan")

    storage = f"sqlite:///{study_path}" if study_path else None
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0),
        pruner=MedianPruner(),
        storage=storage,
        load_if_exists=True,
        study_name=(study_path.stem if study_path else None),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout_seconds)

    return {
        "best_params": study.best_params,
        "best_score": float(study.best_value),
        "n_trials": len(study.trials),
    }
