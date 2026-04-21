"""YAML config loader → typed dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: Path
    symbols: list[str]
    cadence_minutes: int


@dataclass
class FeaturesConfig:
    lags: list[int]
    delta_windows: list[int]
    realized_vol_windows: list[int]


@dataclass
class LabelsConfig:
    vol_sigma_lookback_days: int
    horizons: dict[str, int]


@dataclass
class SplitsConfig:
    n_folds: int
    embargo_bars: int
    min_train_bars: int


@dataclass
class ModelsConfig:
    lightgbm: dict[str, Any]
    linear: dict[str, Any]


@dataclass
class TuneConfig:
    n_trials: int
    timeout_seconds: int
    search_space: dict[str, dict[str, Any]]


@dataclass
class ReportConfig:
    out_dir: Path


@dataclass
class MLConfig:
    data: DataConfig
    features: FeaturesConfig
    labels: LabelsConfig
    splits: SplitsConfig
    models: ModelsConfig
    tune: TuneConfig
    report: ReportConfig

    def horizon_bars(self, name: str) -> int:
        if name not in self.labels.horizons:
            raise KeyError(f"unknown horizon {name!r}; known: {list(self.labels.horizons)}")
        return self.labels.horizons[name]


def load_config(path: Path) -> MLConfig:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return MLConfig(
        data=DataConfig(
            root=Path(raw["data"]["root"]),
            symbols=list(raw["data"]["symbols"]),
            cadence_minutes=int(raw["data"]["cadence_minutes"]),
        ),
        features=FeaturesConfig(
            lags=list(raw["features"]["lags"]),
            delta_windows=list(raw["features"]["delta_windows"]),
            realized_vol_windows=list(raw["features"]["realized_vol_windows"]),
        ),
        labels=LabelsConfig(
            vol_sigma_lookback_days=int(raw["labels"]["vol_sigma_lookback_days"]),
            horizons={str(k): int(v) for k, v in raw["labels"]["horizons"].items()},
        ),
        splits=SplitsConfig(
            n_folds=int(raw["splits"]["n_folds"]),
            embargo_bars=int(raw["splits"]["embargo_bars"]),
            min_train_bars=int(raw["splits"]["min_train_bars"]),
        ),
        models=ModelsConfig(
            lightgbm=dict(raw["models"]["lightgbm"]),
            linear=dict(raw["models"]["linear"]),
        ),
        tune=TuneConfig(
            n_trials=int(raw["tune"]["n_trials"]),
            timeout_seconds=int(raw["tune"]["timeout_seconds"]),
            search_space=dict(raw["tune"]["search_space"]),
        ),
        report=ReportConfig(out_dir=Path(raw["report"]["out_dir"])),
    )
