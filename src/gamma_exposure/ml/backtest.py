"""Run a single backtest: (symbol, target, horizon, model) -> BacktestResult."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from gamma_exposure.ml.config import MLConfig
from gamma_exposure.ml.dataset import load_panel
from gamma_exposure.ml.evaluate import (
    aggregate_folds,
    classification_metrics,
    regression_metrics,
)
from gamma_exposure.ml.features import build_features, engineered_column_names
from gamma_exposure.ml.labels import build_labels
from gamma_exposure.ml.models.base import Model
from gamma_exposure.ml.models.gbm import GBMClassifier, GBMRegressor
from gamma_exposure.ml.models.linear import LinearClassifier, LinearRegressor
from gamma_exposure.ml.models.naive import (
    GexSignHeuristic,
    MeanRegressor,
    PersistenceClassifier,
)
from gamma_exposure.ml.splits import walk_forward_purged


CLASSIFICATION_TARGETS = {"direction", "touch_call", "touch_put"}
REGRESSION_TARGETS = {"vol"}


@dataclass
class FoldResult:
    fold_idx: int
    n_train: int
    n_test: int
    metrics: dict[str, Any]
    skipped_reason: str | None = None


@dataclass
class BacktestResult:
    symbol: str
    target: str
    horizon: str
    horizon_bars: int
    model_name: str
    period: tuple[datetime | None, datetime | None]
    folds: list[FoldResult]
    aggregated: dict[str, dict[str, float]]
    feature_importances: list[tuple[str, float]] | None = None
    tuned_params: dict[str, Any] | None = None
    tuning_warning: str | None = None
    verdict: str = ""
    n_samples_total: int = 0
    features: list[str] = field(default_factory=list)


class _BinaryMajority:
    """Binary naive baseline: predict the training majority class."""

    task = "classification"

    def __init__(self) -> None:
        self._majority: Any = 0

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None:
        vals, counts = np.unique(y, return_counts=True)
        self._majority = vals[int(np.argmax(counts))]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self._majority)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        out = np.zeros((n, 2))
        out[:, int(self._majority)] = 1.0
        return out


def _build_model(model_name: str, target: str, cfg: MLConfig) -> Model:
    if target in CLASSIFICATION_TARGETS:
        if model_name == "naive":
            return PersistenceClassifier() if target == "direction" else _BinaryMajority()
        if model_name == "gex_sign":
            return GexSignHeuristic()
        if model_name == "linear":
            return LinearClassifier(C=cfg.models.linear.get("classifier_C", 1.0))
        if model_name == "lightgbm":
            return GBMClassifier(params=cfg.models.lightgbm)
    elif target in REGRESSION_TARGETS:
        if model_name == "naive":
            return MeanRegressor()
        if model_name == "linear":
            return LinearRegressor(alpha=cfg.models.linear.get("regressor_alpha", 1.0))
        if model_name == "lightgbm":
            return GBMRegressor(params=cfg.models.lightgbm)
    raise ValueError(f"unsupported model_name={model_name!r} for target={target!r}")


def _assemble(
    panel: pl.DataFrame, target: str, horizon_bars: int, cfg: MLConfig
) -> tuple[pl.DataFrame, list[str]]:
    feats = build_features(panel, cfg.features)
    labels = build_labels(
        panel,
        target=target,
        horizon_bars=horizon_bars,
        sigma_lookback_days=cfg.labels.vol_sigma_lookback_days,
    )
    merged = feats.join(labels, on="ts", how="inner")
    feature_names = engineered_column_names(cfg.features) + ["total_gex", "pcr_oi"]
    merged = merged.filter(pl.col("valid")).drop_nulls(subset=feature_names + ["y"])
    return merged, feature_names


def run_backtest(
    *,
    cfg: MLConfig,
    symbol: str,
    target: str,
    horizon: str,
    model_name: str,
    start: datetime | None = None,
    end: datetime | None = None,
    tune: bool = False,
    n_trials: int | None = None,
    study_dir: Path | None = None,
) -> BacktestResult:
    horizon_bars = cfg.horizon_bars(horizon)
    panel = load_panel(
        root=cfg.data.root,
        symbol=symbol,
        start=start or datetime(1970, 1, 1, tzinfo=UTC),
        end=end or datetime(2999, 12, 31, tzinfo=UTC),
    )
    merged, feature_names = _assemble(panel, target, horizon_bars, cfg)
    n = merged.height

    folds = walk_forward_purged(
        n_samples=n,
        n_folds=cfg.splits.n_folds,
        embargo_bars=cfg.splits.embargo_bars,
        horizon_bars=horizon_bars,
        min_train_bars=cfg.splits.min_train_bars,
    )

    X_all = merged.select(feature_names).to_numpy()
    y_all = merged["y"].to_numpy()

    fold_results: list[FoldResult] = []
    per_fold_metrics: list[dict[str, Any]] = []
    fi_last: list[tuple[str, float]] | None = None
    tuned_params_for_report: dict[str, Any] | None = None

    for i, fold in enumerate(folds):
        X_tr, y_tr = X_all[fold.train_idx], y_all[fold.train_idx]
        X_te, y_te = X_all[fold.test_idx], y_all[fold.test_idx]

        if target in CLASSIFICATION_TARGETS and len(np.unique(y_tr)) < 2:
            fold_results.append(
                FoldResult(i, X_tr.shape[0], X_te.shape[0], {}, "single-class train")
            )
            continue

        if model_name == "lightgbm" and tune:
            from gamma_exposure.ml.tuning import tune_lightgbm

            task = "classification" if target in CLASSIFICATION_TARGETS else "regression"
            study_path = (
                (study_dir / f"{symbol}-{target}-{horizon}-fold{i}.db") if study_dir else None
            )
            if study_path is not None:
                study_path.parent.mkdir(parents=True, exist_ok=True)
            tuned = tune_lightgbm(
                X=X_tr,
                y=y_tr,
                feature_names=feature_names,
                task=task,
                search_space=cfg.tune.search_space,
                n_trials=n_trials or cfg.tune.n_trials,
                timeout_seconds=cfg.tune.timeout_seconds,
                inner_folds=3,
                embargo_bars=cfg.splits.embargo_bars,
                horizon_bars=horizon_bars,
                min_train_bars=cfg.splits.min_train_bars // 3,
                study_path=study_path,
            )
            params = {**cfg.models.lightgbm, **tuned["best_params"]}
            model = (
                GBMClassifier(params=params)
                if task == "classification"
                else GBMRegressor(params=params)
            )
            tuned_params_for_report = tuned["best_params"]
        else:
            model = _build_model(model_name, target, cfg)
        model.fit(X_tr, y_tr, feature_names=feature_names)
        y_pred = model.predict(X_te)

        if target in CLASSIFICATION_TARGETS:
            classes = ["down", "flat", "up"] if target == "direction" else [0, 1]
            try:
                proba = model.predict_proba(X_te)
            except NotImplementedError:
                proba = None
            metrics = classification_metrics(y_te, y_pred, proba=proba, classes=classes)
        else:
            baseline = np.full_like(y_te, y_tr.mean(), dtype=float)
            metrics = regression_metrics(y_te, y_pred, y_baseline=baseline)

        fold_results.append(FoldResult(i, X_tr.shape[0], X_te.shape[0], metrics))
        per_fold_metrics.append(metrics)

        if model_name == "lightgbm" and hasattr(model, "feature_importances"):
            fi_last = model.feature_importances()

    aggregated = aggregate_folds(per_fold_metrics)
    period: tuple[datetime | None, datetime | None]
    if n > 0:
        period = (merged["ts"].min(), merged["ts"].max())
    else:
        period = (start, end)

    tuning_warning = None
    if tune and aggregated:
        primary = aggregated.get("accuracy") or aggregated.get("r2_vs_baseline")
        if primary and primary["std"] > abs(primary["mean"]):
            tuning_warning = "tuning unstable (std > |mean|) — defaults recommended"

    result = BacktestResult(
        symbol=symbol,
        target=target,
        horizon=horizon,
        horizon_bars=horizon_bars,
        model_name=model_name,
        period=period,
        folds=fold_results,
        aggregated=aggregated,
        feature_importances=fi_last,
        tuned_params=tuned_params_for_report,
        tuning_warning=tuning_warning,
        n_samples_total=n,
        features=feature_names,
    )
    result.verdict = _verdict(result)
    return result


def _verdict(r: BacktestResult) -> str:
    if not r.aggregated:
        return "no folds completed"
    if r.target in CLASSIFICATION_TARGETS:
        m = r.aggregated.get("accuracy", {})
        return f"accuracy={m.get('mean', float('nan')):.3f} +/- {m.get('std', float('nan')):.3f}"
    m = r.aggregated.get("r2_vs_baseline", {})
    return f"r2_vs_baseline={m.get('mean', float('nan')):.3f} +/- {m.get('std', float('nan')):.3f}"
