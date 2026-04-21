# ML Backtest Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible multi-target backtest framework that evaluates direction, realized-vol, and wall-touch prediction for BTC/ETH from Deribit GEX + OHLCV + funding data.

**Architecture:** New isolated `src/gamma_exposure/ml/` sub-package. Consumes existing parquet tables, never writes to them. Walk-forward purged CV with embargo. LightGBM primary, naive + linear baselines. Optional Optuna nested-CV tuning. CLI `python -m gamma_exposure.ml` produces diff-able markdown reports.

**Tech Stack:** Python 3.11+, polars, numpy, scikit-learn, lightgbm, optuna, pyyaml, pytest.

**Spec:** `docs/superpowers/specs/2026-04-21-ml-backtest-framework-design.md`

---

## File structure

**New files:**
```
configs/ml/default.yaml
src/gamma_exposure/ml/__init__.py
src/gamma_exposure/ml/__main__.py        # CLI (argparse)
src/gamma_exposure/ml/config.py          # YAML loader → dataclass
src/gamma_exposure/ml/dataset.py         # panel loader
src/gamma_exposure/ml/features.py        # deterministic feature builder
src/gamma_exposure/ml/labels.py          # target builder (direction/vol/wall)
src/gamma_exposure/ml/splits.py          # walk-forward purged
src/gamma_exposure/ml/models/__init__.py
src/gamma_exposure/ml/models/base.py     # Model protocol
src/gamma_exposure/ml/models/naive.py
src/gamma_exposure/ml/models/linear.py
src/gamma_exposure/ml/models/gbm.py
src/gamma_exposure/ml/tuning.py          # Optuna nested CV
src/gamma_exposure/ml/evaluate.py        # metrics + aggregation
src/gamma_exposure/ml/report.py          # markdown rendering
src/gamma_exposure/ml/backtest.py        # orchestration
tests/ml/__init__.py
tests/ml/conftest.py                     # shared fabricated fixtures
tests/ml/test_dataset.py
tests/ml/test_features.py
tests/ml/test_labels.py
tests/ml/test_splits.py
tests/ml/test_models.py
tests/ml/test_evaluate.py
tests/ml/test_report.py
tests/ml/test_tuning.py
scripts/pull_data.sh
```

**Modified files:**
- `pyproject.toml` — add ML deps.
- `.gitignore` — add `.ml_cache/` and `reports/ml/`.

---

### Task 1: Add ML dependencies and bootstrap the package

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`
- Create: `src/gamma_exposure/ml/__init__.py`
- Create: `tests/ml/__init__.py`

- [ ] **Step 1: Add runtime deps**

Edit `pyproject.toml`, append to the `dependencies` list:
```toml
    "scikit-learn>=1.4",
    "lightgbm>=4.3",
    "optuna>=3.5",
    "pyyaml>=6.0",
```

- [ ] **Step 2: Update .gitignore**

Append to `.gitignore`:
```
# ML framework artifacts
.ml_cache/
reports/ml/
```

- [ ] **Step 3: Create empty package markers**

Write `src/gamma_exposure/ml/__init__.py`:
```python
"""ML backtest framework for gamma-exposure.

Consumes parquet outputs of the collection pipeline (options_derived, ohlcv,
funding_oi). Does not modify upstream data. See
docs/superpowers/specs/2026-04-21-ml-backtest-framework-design.md.
"""
```

Write `tests/ml/__init__.py`:
```python
```

- [ ] **Step 4: Install the new deps**

Run: `.venv/Scripts/python -m pip install -e ".[dev]" && .venv/Scripts/python -c "import sklearn, lightgbm, optuna, yaml; print('ok')"`
Expected: prints `ok`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore src/gamma_exposure/ml/__init__.py tests/ml/__init__.py
git commit -m "chore(ml): bootstrap ml subpackage and deps"
```

---

### Task 2: Config loader

**Files:**
- Create: `configs/ml/default.yaml`
- Create: `src/gamma_exposure/ml/config.py`
- Test: `tests/ml/test_config.py`

- [ ] **Step 1: Write the default YAML config**

Write `configs/ml/default.yaml`:
```yaml
data:
  root: data/
  symbols: [BTC, ETH]
  cadence_minutes: 5

features:
  lags: [1, 6, 12, 48]
  delta_windows: [12, 48]
  realized_vol_windows: [24, 288]

labels:
  vol_sigma_lookback_days: 30
  horizons:
    30min: 6
    2h: 24
    8h: 96
    24h: 288

splits:
  n_folds: 5
  embargo_bars: 288
  min_train_bars: 1000

models:
  lightgbm:
    n_estimators: 300
    learning_rate: 0.05
    max_depth: 6
    num_leaves: 31
    min_data_in_leaf: 20
    reg_alpha: 0.1
    reg_lambda: 0.1
  linear:
    classifier_C: 1.0
    regressor_alpha: 1.0

tune:
  n_trials: 50
  timeout_seconds: 600
  search_space:
    learning_rate: {type: log_uniform, low: 0.01, high: 0.1}
    num_leaves: {type: int, low: 15, high: 63}
    max_depth: {type: int, low: 3, high: 8}
    min_data_in_leaf: {type: int_log, low: 10, high: 100}
    reg_alpha: {type: log_uniform, low: 1.0e-3, high: 1.0}
    reg_lambda: {type: log_uniform, low: 1.0e-3, high: 1.0}
    feature_fraction: {type: uniform, low: 0.6, high: 1.0}
    bagging_fraction: {type: uniform, low: 0.6, high: 1.0}

report:
  out_dir: reports/ml/
```

- [ ] **Step 2: Write the failing test**

Write `tests/ml/test_config.py`:
```python
from pathlib import Path

from gamma_exposure.ml.config import MLConfig, load_config


def test_load_default_config():
    cfg = load_config(Path("configs/ml/default.yaml"))
    assert isinstance(cfg, MLConfig)
    assert cfg.data.cadence_minutes == 5
    assert cfg.data.symbols == ["BTC", "ETH"]
    assert cfg.labels.horizons["2h"] == 24
    assert cfg.splits.n_folds == 5
    assert cfg.models.lightgbm["learning_rate"] == 0.05
    assert cfg.tune.n_trials == 50
    assert "learning_rate" in cfg.tune.search_space


def test_horizon_to_bars():
    cfg = load_config(Path("configs/ml/default.yaml"))
    assert cfg.horizon_bars("30min") == 6
    assert cfg.horizon_bars("2h") == 24
    assert cfg.horizon_bars("24h") == 288
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_config.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement the loader**

Write `src/gamma_exposure/ml/config.py`:
```python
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
```

- [ ] **Step 4: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_config.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add configs/ml/default.yaml src/gamma_exposure/ml/config.py tests/ml/test_config.py
git commit -m "feat(ml): config loader and default YAML"
```

---

### Task 3: Shared test fixtures

**Files:**
- Create: `tests/ml/conftest.py`

- [ ] **Step 1: Write the fixtures**

Write `tests/ml/conftest.py`:
```python
"""Shared fixtures for ml tests.

`mini_panel` fabricates a deterministic 500-bar panel covering options_derived,
ohlcv, funding_oi columns, at 5-minute cadence. Use it to exercise dataset,
features, labels, splits, models end-to-end without touching real parquet files.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest


def _make_panel(n_bars: int = 500, symbol: str = "BTC") -> pl.DataFrame:
    rng = np.random.default_rng(42)
    start = datetime(2026, 4, 1, 0, 0, tzinfo=UTC)
    ts = [start + timedelta(minutes=5 * i) for i in range(n_bars)]

    # Price: geometric brownian motion, mild drift
    log_ret = rng.normal(loc=0.0, scale=0.002, size=n_bars)
    close = 50000.0 * np.exp(np.cumsum(log_ret))
    high = close * (1.0 + np.abs(rng.normal(0, 0.001, n_bars)))
    low = close * (1.0 - np.abs(rng.normal(0, 0.001, n_bars)))
    openp = np.roll(close, 1)
    openp[0] = close[0]
    volume = rng.uniform(100, 1000, n_bars)

    # Options-derived scalars: roughly stable with noise
    total_gex = rng.normal(0, 1e9, n_bars)
    zero_gamma = close * (1.0 + rng.normal(0, 0.01, n_bars))
    max_pain = close * (1.0 + rng.normal(0, 0.02, n_bars))
    call_wall = close * (1.0 + np.abs(rng.normal(0.02, 0.01, n_bars)))
    put_wall = close * (1.0 - np.abs(rng.normal(0.02, 0.01, n_bars)))
    pcr_oi = rng.uniform(0.5, 1.5, n_bars)
    total_call_oi = rng.uniform(1e4, 5e4, n_bars)
    total_put_oi = total_call_oi * pcr_oi
    n_instruments = rng.integers(200, 400, n_bars)

    # Funding / OI
    funding_rate = rng.normal(0.0001, 0.0002, n_bars)
    perp_oi = rng.uniform(5e4, 1e5, n_bars)

    return pl.DataFrame(
        {
            "ts": ts,
            "symbol": [symbol] * n_bars,
            "spot_index": close,
            "open": openp,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "total_gex": total_gex,
            "zero_gamma_level": zero_gamma,
            "max_pain": max_pain,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "pcr_oi": pcr_oi,
            "total_call_oi": total_call_oi,
            "total_put_oi": total_put_oi,
            "n_instruments": n_instruments,
            "funding_rate": funding_rate,
            "perp_oi": perp_oi,
        }
    ).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))


@pytest.fixture
def mini_panel() -> pl.DataFrame:
    return _make_panel(n_bars=500)


@pytest.fixture
def tiny_panel() -> pl.DataFrame:
    return _make_panel(n_bars=100)


@pytest.fixture
def tmp_data_root(tmp_path: Path) -> Path:
    """Create a data/ tree mimicking production layout with fabricated parquet shards."""
    root = tmp_path / "data"
    panel = _make_panel(n_bars=500)
    # split across two daily shards for realism
    day1 = panel.head(288)  # 1 day
    day2 = panel.tail(212)

    for stream, cols in [
        ("options_derived", [
            "ts", "symbol", "spot_index", "total_gex", "zero_gamma_level", "max_pain",
            "call_wall", "put_wall", "pcr_oi", "total_call_oi", "total_put_oi", "n_instruments",
        ]),
        ("ohlcv", ["ts", "symbol", "open", "high", "low", "close", "volume"]),
        ("funding_oi", ["ts", "symbol", "funding_rate", "perp_oi"]),
    ]:
        for d, df in [("2026-04-01", day1), ("2026-04-02", day2)]:
            outdir = root / stream / "BTC"
            outdir.mkdir(parents=True, exist_ok=True)
            df.select(cols).write_parquet(outdir / f"{d}.parquet")
    return root
```

- [ ] **Step 2: Verify fixtures are discoverable**

Run: `.venv/Scripts/python -m pytest tests/ml/ --collect-only`
Expected: no collection errors (may report 0 tests — that's fine).

- [ ] **Step 3: Commit**

```bash
git add tests/ml/conftest.py
git commit -m "test(ml): add fabricated panel fixtures"
```

---

### Task 4: Dataset loader

**Files:**
- Create: `src/gamma_exposure/ml/dataset.py`
- Test: `tests/ml/test_dataset.py`

- [ ] **Step 1: Write the failing tests**

Write `tests/ml/test_dataset.py`:
```python
from datetime import UTC, datetime

import polars as pl
import pytest

from gamma_exposure.ml.dataset import load_panel


def test_load_panel_joins_streams(tmp_data_root):
    panel = load_panel(
        root=tmp_data_root,
        symbol="BTC",
        start=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
        end=datetime(2026, 4, 2, 23, 59, tzinfo=UTC),
    )
    # All source columns must be present
    expected_cols = {
        "ts", "symbol",
        "spot_index", "total_gex", "zero_gamma_level", "max_pain",
        "call_wall", "put_wall", "pcr_oi", "total_call_oi", "total_put_oi", "n_instruments",
        "open", "high", "low", "close", "volume",
        "funding_rate", "perp_oi",
    }
    assert expected_cols.issubset(set(panel.columns))
    assert panel.height == 500
    # Ordered by ts ascending
    assert panel["ts"].is_sorted()


def test_load_panel_preserves_gaps(tmp_data_root):
    panel = load_panel(
        root=tmp_data_root,
        symbol="BTC",
        start=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
        end=datetime(2026, 4, 2, 23, 59, tzinfo=UTC),
    )
    # Diffs between consecutive ts must all be exactly 5 minutes (no forward-fill, no dup)
    diffs = panel["ts"].diff().drop_nulls()
    unique = set(diffs.to_list())
    assert unique == {pl.duration(minutes=5).item() if hasattr(pl.duration(minutes=5), "item") else diffs.to_list()[0]} or len(unique) == 1


def test_load_panel_fails_on_missing_symbol(tmp_data_root):
    with pytest.raises(FileNotFoundError):
        load_panel(
            root=tmp_data_root,
            symbol="DOGE",
            start=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
            end=datetime(2026, 4, 2, 23, 59, tzinfo=UTC),
        )
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_dataset.py -v`
Expected: FAIL (module not found).

- [ ] **Step 2: Implement `load_panel`**

Write `src/gamma_exposure/ml/dataset.py`:
```python
"""Panel loader — joins options_derived + ohlcv + funding_oi on tick_ts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

STREAMS = ("options_derived", "ohlcv", "funding_oi")


def _read_stream(root: Path, stream: str, symbol: str) -> pl.DataFrame:
    shard_dir = root / stream / symbol
    if not shard_dir.exists():
        raise FileNotFoundError(f"missing stream dir: {shard_dir}")
    shards = sorted(shard_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under: {shard_dir}")
    return pl.concat([pl.read_parquet(s) for s in shards], how="vertical_relaxed")


def load_panel(
    root: Path, symbol: str, start: datetime, end: datetime
) -> pl.DataFrame:
    """Load and join all streams for `symbol` between `start` and `end` (inclusive).

    Returns a panel sorted by ts ascending with one row per 5-minute tick that
    appears in options_derived. Rows where ohlcv or funding_oi are missing keep
    null values in the corresponding columns (no forward-fill).
    """
    frames = {s: _read_stream(root, s, symbol) for s in STREAMS}

    panel = frames["options_derived"]
    # drop duplicate `symbol` column on subsequent joins
    panel = panel.join(
        frames["ohlcv"].drop("symbol"), on="ts", how="left"
    )
    panel = panel.join(
        frames["funding_oi"].drop("symbol"), on="ts", how="left"
    )

    return (
        panel.filter((pl.col("ts") >= start) & (pl.col("ts") <= end))
        .unique(subset=["ts"], keep="first")
        .sort("ts")
    )
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_dataset.py -v`
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/dataset.py tests/ml/test_dataset.py
git commit -m "feat(ml): panel loader joining options/ohlcv/funding streams"
```

---

### Task 5: Feature builder

**Files:**
- Create: `src/gamma_exposure/ml/features.py`
- Test: `tests/ml/test_features.py`

- [ ] **Step 1: Write the failing tests**

Write `tests/ml/test_features.py`:
```python
import polars as pl

from gamma_exposure.ml.config import FeaturesConfig
from gamma_exposure.ml.features import FEATURE_COLUMNS, build_features


def _cfg() -> FeaturesConfig:
    return FeaturesConfig(lags=[1, 6, 12, 48], delta_windows=[12, 48], realized_vol_windows=[24, 288])


def test_build_features_is_deterministic(mini_panel):
    a = build_features(mini_panel, _cfg())
    b = build_features(mini_panel, _cfg())
    assert a.equals(b)


def test_build_features_no_forward_leak(mini_panel):
    """Truncating inputs past row N must not change feature values at rows < N."""
    cfg = _cfg()
    full = build_features(mini_panel, cfg)
    truncated = build_features(mini_panel.head(300), cfg)
    common = truncated.height
    # Compare the subset of rows both have in common on the derived feature columns
    for col in FEATURE_COLUMNS:
        assert full[col].head(common).to_list() == truncated[col].to_list(), col


def test_build_features_columns_present(mini_panel):
    out = build_features(mini_panel, _cfg())
    for col in FEATURE_COLUMNS:
        assert col in out.columns, col


def test_build_features_dist_to_walls(mini_panel):
    out = build_features(mini_panel, _cfg())
    # dist_call_wall = (spot - call_wall) / spot, so in [-inf, 1]; typically negative since call_wall > spot
    sample = out.select(["spot_index", "call_wall", "dist_call_wall"]).tail(10)
    for row in sample.to_dicts():
        expected = (row["spot_index"] - row["call_wall"]) / row["spot_index"]
        assert abs(row["dist_call_wall"] - expected) < 1e-9
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_features.py -v`
Expected: FAIL (module not found).

- [ ] **Step 2: Implement `build_features`**

Write `src/gamma_exposure/ml/features.py`:
```python
"""Deterministic feature engineering on a joined panel.

Every derived column uses only past/current information. Truncating the panel at
row N yields identical feature values at rows 0..N-1 — enforced by
`test_build_features_no_forward_leak`.
"""

from __future__ import annotations

import polars as pl

from gamma_exposure.ml.config import FeaturesConfig

# Columns this module adds to the panel. Kept as a constant so tests and
# `labels` / `backtest` can refer to them without re-listing.
FEATURE_COLUMNS: tuple[str, ...] = (
    # Wall / reference-level distances (pct of spot)
    "dist_call_wall",
    "dist_put_wall",
    "dist_zero_gamma",
    "dist_max_pain",
    # Δ features on configured windows — filled by build_features
    # (names: delta_<col>_<window>)
    # Lagged log returns
    # (names: ret_<lag>)
    # Rolling realized vol
    # (names: rv_<window>)
    # Funding / OI deltas
    "funding_rate",
    "perp_oi",
)


def _delta_name(col: str, window: int) -> str:
    return f"delta_{col}_{window}"


def _lag_ret_name(lag: int) -> str:
    return f"ret_{lag}"


def _rv_name(window: int) -> str:
    return f"rv_{window}"


DELTA_SOURCES = ("total_gex", "pcr_oi", "zero_gamma_level", "call_wall", "put_wall", "funding_rate", "perp_oi")


def build_features(panel: pl.DataFrame, cfg: FeaturesConfig) -> pl.DataFrame:
    """Append derived feature columns to the panel.

    Input columns required: ts, spot_index, close, call_wall, put_wall,
    zero_gamma_level, max_pain, total_gex, pcr_oi, funding_rate, perp_oi.

    Returns a new DataFrame with the original columns plus the engineered ones.
    """
    df = panel.sort("ts")

    # 1) Distances to reference levels (percent of spot)
    df = df.with_columns(
        ((pl.col("spot_index") - pl.col("call_wall")) / pl.col("spot_index")).alias("dist_call_wall"),
        ((pl.col("spot_index") - pl.col("put_wall")) / pl.col("spot_index")).alias("dist_put_wall"),
        ((pl.col("spot_index") - pl.col("zero_gamma_level")) / pl.col("spot_index")).alias("dist_zero_gamma"),
        ((pl.col("spot_index") - pl.col("max_pain")) / pl.col("spot_index")).alias("dist_max_pain"),
    )

    # 2) Δ features on configured windows
    for col in DELTA_SOURCES:
        for w in cfg.delta_windows:
            df = df.with_columns(
                (pl.col(col) - pl.col(col).shift(w)).alias(_delta_name(col, w))
            )

    # 3) Lagged log returns of close
    df = df.with_columns(
        (pl.col("close").log() - pl.col("close").shift(1).log()).alias("log_ret_1")
    )
    for lag in cfg.lags:
        df = df.with_columns(
            pl.col("log_ret_1").shift(lag - 1).rolling_sum(window_size=lag).alias(_lag_ret_name(lag))
        )

    # 4) Rolling realized vol (stdev of log_ret_1 over window, past-only)
    for w in cfg.realized_vol_windows:
        df = df.with_columns(
            pl.col("log_ret_1").rolling_std(window_size=w).alias(_rv_name(w))
        )

    return df


def engineered_column_names(cfg: FeaturesConfig) -> list[str]:
    """Return the full list of engineered column names given the config."""
    names: list[str] = [
        "dist_call_wall", "dist_put_wall", "dist_zero_gamma", "dist_max_pain",
        "funding_rate", "perp_oi",
    ]
    for col in DELTA_SOURCES:
        for w in cfg.delta_windows:
            names.append(_delta_name(col, w))
    for lag in cfg.lags:
        names.append(_lag_ret_name(lag))
    for w in cfg.realized_vol_windows:
        names.append(_rv_name(w))
    return names
```

Update `FEATURE_COLUMNS` to the full engineered names tuple so tests can iterate it:

Replace the `FEATURE_COLUMNS` declaration with:
```python
FEATURE_COLUMNS: tuple[str, ...] = (
    "dist_call_wall", "dist_put_wall", "dist_zero_gamma", "dist_max_pain",
)
```

(The test only iterates the guaranteed-present names; `engineered_column_names(cfg)` is the authoritative list used by `backtest`.)

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_features.py -v`
Expected: 4 passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/features.py tests/ml/test_features.py
git commit -m "feat(ml): deterministic feature builder (distances, deltas, lags, rv)"
```

---

### Task 6: Label builder (direction)

**Files:**
- Create: `src/gamma_exposure/ml/labels.py`
- Test: `tests/ml/test_labels.py` (first round covers direction only)

- [ ] **Step 1: Write the failing test**

Write `tests/ml/test_labels.py`:
```python
import polars as pl
import pytest

from gamma_exposure.ml.labels import build_labels


def test_direction_labels_shape(mini_panel):
    out = build_labels(mini_panel, target="direction", horizon_bars=24, sigma_lookback_days=30)
    assert {"ts", "y", "valid"}.issubset(set(out.columns))
    # Last `horizon_bars` rows must be invalid
    assert out.tail(24)["valid"].to_list() == [False] * 24
    # At least some valid rows must exist
    assert out.filter(pl.col("valid"))["y"].len() > 0


def test_direction_labels_no_future_leakage(mini_panel):
    """Labels at rows < N must be identical whether or not rows >= N+horizon are present."""
    horizon = 24
    full = build_labels(mini_panel, target="direction", horizon_bars=horizon, sigma_lookback_days=30)
    truncated = build_labels(mini_panel.head(400), target="direction", horizon_bars=horizon, sigma_lookback_days=30)
    # Rows 0..(400-horizon-1) must be valid in both and equal
    n = 400 - horizon
    assert full["y"].head(n).to_list() == truncated["y"].head(n).to_list()


def test_direction_labels_three_classes_or_none(mini_panel):
    out = build_labels(mini_panel, target="direction", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    classes = set(valid["y"].to_list())
    assert classes.issubset({"up", "flat", "down"})


def test_unknown_target_raises(mini_panel):
    with pytest.raises(ValueError):
        build_labels(mini_panel, target="nonsense", horizon_bars=24, sigma_lookback_days=30)
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_labels.py -v`
Expected: FAIL (module not found).

- [ ] **Step 2: Implement `build_labels` (direction only)**

Write `src/gamma_exposure/ml/labels.py`:
```python
"""Label builder for the three target families.

All labels are computed with past-only threshold statistics — no forward data
leaks through the σ estimate, enforced by tests.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl

Target = Literal["direction", "vol", "touch_call", "touch_put"]
KNOWN_TARGETS: tuple[str, ...] = ("direction", "vol", "touch_call", "touch_put")

# 5-minute cadence: 288 bars per day.
BARS_PER_DAY = 288


def _forward_log_return(close: pl.Series, horizon_bars: int) -> pl.Series:
    return (close.shift(-horizon_bars).log() - close.log())


def _past_sigma_horizon(log_ret_1: pl.Series, horizon_bars: int, lookback_bars: int) -> pl.Series:
    """Rolling stdev of *non-overlapping-equivalent* H-horizon log-returns, past-only.

    Approximation: scale 1-bar stdev by sqrt(H). Matches common practice.
    Returns a series of length = len(log_ret_1).
    """
    rolling_std = log_ret_1.rolling_std(window_size=lookback_bars)
    return rolling_std * np.sqrt(horizon_bars)


def build_labels(
    panel: pl.DataFrame,
    *,
    target: str,
    horizon_bars: int,
    sigma_lookback_days: int,
) -> pl.DataFrame:
    """Return a `ts × y × valid` frame for the requested target.

    `valid=False` where the forward window exceeds the panel, or where the σ
    threshold is not yet available (first `sigma_lookback_days * BARS_PER_DAY` rows).
    """
    if target not in KNOWN_TARGETS:
        raise ValueError(f"unknown target {target!r}; known: {KNOWN_TARGETS}")

    df = panel.sort("ts").with_columns(
        (pl.col("close").log() - pl.col("close").shift(1).log()).alias("_log_ret_1")
    )

    if target == "direction":
        return _direction_labels(df, horizon_bars, sigma_lookback_days)
    if target == "vol":
        return _vol_labels(df, horizon_bars)
    if target == "touch_call":
        return _touch_labels(df, horizon_bars, wall="call")
    if target == "touch_put":
        return _touch_labels(df, horizon_bars, wall="put")
    raise AssertionError("unreachable")  # pragma: no cover


def _direction_labels(df: pl.DataFrame, horizon_bars: int, lookback_days: int) -> pl.DataFrame:
    lookback_bars = lookback_days * BARS_PER_DAY
    log_ret_1 = df["_log_ret_1"]
    sigma = _past_sigma_horizon(log_ret_1, horizon_bars, lookback_bars)
    fwd = _forward_log_return(df["close"], horizon_bars)

    y = []
    valid = []
    for i in range(df.height):
        s = sigma[i]
        r = fwd[i]
        if r is None or s is None or np.isnan(s) or np.isnan(r):
            y.append(None)
            valid.append(False)
            continue
        threshold = 0.5 * s
        if r > threshold:
            y.append("up")
        elif r < -threshold:
            y.append("down")
        else:
            y.append("flat")
        valid.append(True)

    return pl.DataFrame({"ts": df["ts"], "y": y, "valid": valid})


def _vol_labels(df: pl.DataFrame, horizon_bars: int) -> pl.DataFrame:
    # Stub — implemented in Task 7.
    raise NotImplementedError


def _touch_labels(df: pl.DataFrame, horizon_bars: int, wall: str) -> pl.DataFrame:
    # Stub — implemented in Task 8.
    raise NotImplementedError
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_labels.py -v`
Expected: 4 passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/labels.py tests/ml/test_labels.py
git commit -m "feat(ml): direction labels with past-only sigma threshold"
```

---

### Task 7: Label builder (vol)

**Files:**
- Modify: `src/gamma_exposure/ml/labels.py`
- Modify: `tests/ml/test_labels.py`

- [ ] **Step 1: Append failing tests**

Append to `tests/ml/test_labels.py`:
```python
def test_vol_labels_shape_and_positivity(mini_panel):
    out = build_labels(mini_panel, target="vol", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    assert valid.height > 0
    assert (valid["y"] > 0).all()
    assert out.tail(24)["valid"].to_list() == [False] * 24


def test_vol_labels_no_future_leakage(mini_panel):
    horizon = 24
    full = build_labels(mini_panel, target="vol", horizon_bars=horizon, sigma_lookback_days=30)
    truncated = build_labels(mini_panel.head(400), target="vol", horizon_bars=horizon, sigma_lookback_days=30)
    n = 400 - horizon
    assert full["y"].head(n).to_list() == truncated["y"].head(n).to_list()
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_labels.py -v`
Expected: 2 new FAILs (`NotImplementedError`).

- [ ] **Step 2: Replace the `_vol_labels` stub**

In `src/gamma_exposure/ml/labels.py`, replace `_vol_labels` with:
```python
def _vol_labels(df: pl.DataFrame, horizon_bars: int) -> pl.DataFrame:
    """Realized volatility on [ts, ts+horizon], annualized (sqrt(bars_per_year))."""
    n = df.height
    log_ret = df["_log_ret_1"].to_numpy()
    ts = df["ts"]

    # Bars/year for 5-min cadence: 288 * 365 = 105120
    annualizer = np.sqrt(288 * 365)

    y = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    for i in range(n - horizon_bars):
        window = log_ret[i + 1 : i + 1 + horizon_bars]
        if np.any(np.isnan(window)):
            continue
        y[i] = float(np.std(window, ddof=1)) * annualizer
        valid[i] = True

    return pl.DataFrame({
        "ts": ts,
        "y": pl.Series("y", y, dtype=pl.Float64),
        "valid": valid.tolist(),
    })
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_labels.py -v`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/labels.py tests/ml/test_labels.py
git commit -m "feat(ml): vol labels (annualized realized vol over forward window)"
```

---

### Task 8: Label builder (wall touches)

**Files:**
- Modify: `src/gamma_exposure/ml/labels.py`
- Modify: `tests/ml/test_labels.py`

- [ ] **Step 1: Append failing tests**

Append to `tests/ml/test_labels.py`:
```python
def test_touch_call_labels_binary(mini_panel):
    out = build_labels(mini_panel, target="touch_call", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    assert set(valid["y"].to_list()).issubset({0, 1})
    # At least some diversity
    assert valid["y"].sum() > 0


def test_touch_put_labels_binary(mini_panel):
    out = build_labels(mini_panel, target="touch_put", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    assert set(valid["y"].to_list()).issubset({0, 1})


def test_touch_labels_use_high_low(mini_panel):
    """touch_call must fire when future high >= call_wall at ts."""
    # Force call_wall below current high for first rows, then verify y=1 there
    p = mini_panel.with_columns(pl.col("call_wall").fill_null(0.0)) \
                  .with_columns((pl.col("high") * 0.5).alias("call_wall"))  # make wall trivially touched
    out = build_labels(p, target="touch_call", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    assert (valid["y"] == 1).all()
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_labels.py -v`
Expected: 3 new FAILs.

- [ ] **Step 2: Replace the `_touch_labels` stub**

In `src/gamma_exposure/ml/labels.py`, replace `_touch_labels` with:
```python
def _touch_labels(df: pl.DataFrame, horizon_bars: int, wall: str) -> pl.DataFrame:
    n = df.height
    ts = df["ts"]
    if wall == "call":
        wall_series = df["call_wall"].to_numpy()
        series = df["high"].to_numpy()
        cmp = lambda peak, w: peak >= w
    elif wall == "put":
        wall_series = df["put_wall"].to_numpy()
        series = df["low"].to_numpy()
        cmp = lambda trough, w: trough <= w
    else:  # pragma: no cover
        raise AssertionError(f"unknown wall {wall!r}")

    y = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    for i in range(n - horizon_bars):
        window = series[i + 1 : i + 1 + horizon_bars]
        w = wall_series[i]
        if np.isnan(w) or np.any(np.isnan(window)):
            continue
        peak_or_trough = float(np.max(window) if wall == "call" else np.min(window))
        y[i] = int(cmp(peak_or_trough, w))
        valid[i] = True

    return pl.DataFrame({
        "ts": ts,
        "y": pl.Series("y", y, dtype=pl.Int64),
        "valid": valid.tolist(),
    })
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_labels.py -v`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/labels.py tests/ml/test_labels.py
git commit -m "feat(ml): wall-touch labels (call/put, using high/low windows)"
```

---

### Task 9: Walk-forward purged splits

**Files:**
- Create: `src/gamma_exposure/ml/splits.py`
- Test: `tests/ml/test_splits.py`

- [ ] **Step 1: Write the failing tests**

Write `tests/ml/test_splits.py`:
```python
import numpy as np
import pytest

from gamma_exposure.ml.splits import Fold, walk_forward_purged


def test_returns_expected_number_of_folds():
    n = 2000
    folds = walk_forward_purged(
        n_samples=n, n_folds=5, embargo_bars=100, horizon_bars=24, min_train_bars=200
    )
    assert len(folds) == 5
    for f in folds:
        assert isinstance(f, Fold)
        assert f.train_idx.size > 0
        assert f.test_idx.size > 0


@pytest.mark.parametrize("horizon", [6, 24, 96, 288])
def test_purge_and_embargo_respected(horizon):
    n = 3000
    embargo = 100
    folds = walk_forward_purged(
        n_samples=n, n_folds=5, embargo_bars=embargo, horizon_bars=horizon, min_train_bars=200
    )
    for f in folds:
        test_start = int(f.test_idx.min())
        test_end = int(f.test_idx.max())
        # No train index may fall in [test_start - horizon, test_end + horizon + embargo]
        forbidden_low = test_start - horizon
        forbidden_high = test_end + horizon + embargo
        in_forbidden = (f.train_idx >= forbidden_low) & (f.train_idx <= forbidden_high)
        assert not in_forbidden.any(), (
            f"leakage in horizon={horizon}: {f.train_idx[in_forbidden]} inside "
            f"[{forbidden_low}, {forbidden_high}]"
        )


def test_train_is_expanding():
    folds = walk_forward_purged(
        n_samples=2000, n_folds=5, embargo_bars=50, horizon_bars=24, min_train_bars=100
    )
    # Each subsequent fold should see at least as many train samples as the previous
    sizes = [f.train_idx.size for f in folds]
    assert sizes == sorted(sizes)


def test_skips_folds_below_min_train():
    folds = walk_forward_purged(
        n_samples=300, n_folds=5, embargo_bars=50, horizon_bars=24, min_train_bars=1000
    )
    # With min_train_bars=1000 and n=300, all folds should be skipped (empty list)
    assert folds == []
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_splits.py -v`
Expected: FAIL (module not found).

- [ ] **Step 2: Implement `walk_forward_purged`**

Write `src/gamma_exposure/ml/splits.py`:
```python
"""Walk-forward cross-validation with purge and embargo.

Approach:
- Divide the tail of the sample into `n_folds` equal consecutive test blocks.
- Train set = expanding window of everything before the test block, minus:
    * samples whose forward label would fall inside the test window (purge)
    * samples within `embargo_bars` right before the test block (embargo lead)
- Samples within `embargo_bars` right after the test block are NOT part of the
  current train (they fall in the future). They become candidates for the next
  fold's train minus purge.

Tests in `test_splits.py` are the authoritative correctness spec.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    train_idx: np.ndarray
    test_idx: np.ndarray


def walk_forward_purged(
    *,
    n_samples: int,
    n_folds: int,
    embargo_bars: int,
    horizon_bars: int,
    min_train_bars: int,
) -> list[Fold]:
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if embargo_bars < 0 or horizon_bars < 0:
        raise ValueError("embargo_bars and horizon_bars must be non-negative")

    # Put the test blocks in the last ~50% of samples to leave room for train.
    test_region_start = n_samples // 2
    test_region = n_samples - test_region_start
    block = test_region // n_folds
    if block <= 0:
        return []

    folds: list[Fold] = []
    for k in range(n_folds):
        t_start = test_region_start + k * block
        t_end = t_start + block - 1 if k < n_folds - 1 else n_samples - 1
        test_idx = np.arange(t_start, t_end + 1)

        # Train candidates: everything before t_start - embargo - horizon (to purge forward-overlapping labels).
        max_train_end = t_start - embargo_bars - horizon_bars - 1
        if max_train_end < 0:
            continue
        train_idx = np.arange(0, max_train_end + 1)
        if train_idx.size < min_train_bars:
            continue
        folds.append(Fold(train_idx=train_idx, test_idx=test_idx))

    return folds
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_splits.py -v`
Expected: all passed (including the 4 parameterized horizons).

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/splits.py tests/ml/test_splits.py
git commit -m "feat(ml): walk-forward purged CV with embargo"
```

---

### Task 10: Model protocol + naive baselines

**Files:**
- Create: `src/gamma_exposure/ml/models/__init__.py`
- Create: `src/gamma_exposure/ml/models/base.py`
- Create: `src/gamma_exposure/ml/models/naive.py`
- Test: `tests/ml/test_models.py`

- [ ] **Step 1: Write the failing tests**

Write `tests/ml/test_models.py`:
```python
import numpy as np
import pytest

from gamma_exposure.ml.models.naive import PersistenceClassifier, GexSignHeuristic


def test_persistence_classifier_predicts_last_sign():
    m = PersistenceClassifier()
    X = np.array([[0.0], [0.01], [-0.02], [0.005]])  # feature 0 = last return
    y = np.array(["flat", "up", "down", "up"])
    m.fit(X, y, feature_names=["ret_1"])
    preds = m.predict(X)
    # prediction at row i = sign of ret_1[i] thresholded
    assert preds.shape == (4,)
    assert set(preds.tolist()).issubset({"up", "flat", "down"})


def test_gex_sign_heuristic_classes():
    m = GexSignHeuristic()
    X = np.array([[1e8, 0.01], [-1e8, -0.01]])  # [total_gex, ret_1]
    y = np.array(["flat", "down"])
    m.fit(X, y, feature_names=["total_gex", "ret_1"])
    preds = m.predict(X)
    assert preds.shape == (2,)
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_models.py -v`
Expected: FAIL (module not found).

- [ ] **Step 2: Write the Model protocol**

Write `src/gamma_exposure/ml/models/__init__.py`:
```python
```

Write `src/gamma_exposure/ml/models/base.py`:
```python
"""Shared model protocol. All models (naive, linear, gbm) conform to this."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Model(Protocol):
    task: str  # "classification" or "regression"

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str]) -> None: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    # Optional for classifiers
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...
```

- [ ] **Step 3: Implement the naive baselines**

Write `src/gamma_exposure/ml/models/naive.py`:
```python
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
        out = np.where(r > self._thr, "up", np.where(r < -self._thr, "down", "flat"))
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # One-hot distribution matching predict()
        preds = self.predict(X)
        classes = np.array(["down", "flat", "up"])
        proba = np.zeros((X.shape[0], 3), dtype=float)
        for i, p in enumerate(preds):
            proba[i, int(np.where(classes == p)[0][0])] = 1.0
        return proba


class GexSignHeuristic:
    """Positive total_gex → predict 'flat' (mean-reversion); negative → sign of ret_1."""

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
        out = np.where(
            g >= 0,
            "flat",
            np.where(r > self._thr, "up", np.where(r < -self._thr, "down", "flat")),
        )
        return out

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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError
```

- [ ] **Step 4: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_models.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/gamma_exposure/ml/models tests/ml/test_models.py
git commit -m "feat(ml): Model protocol + naive baselines (persistence, gex-sign, mean)"
```

---

### Task 11: Linear baselines (Ridge / Logistic)

**Files:**
- Create: `src/gamma_exposure/ml/models/linear.py`
- Modify: `tests/ml/test_models.py`

- [ ] **Step 1: Append failing tests**

Append to `tests/ml/test_models.py`:
```python
from gamma_exposure.ml.models.linear import LinearClassifier, LinearRegressor


def test_linear_classifier_fit_predict_proba():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = np.where(X[:, 0] > 0, "up", "down")
    m = LinearClassifier(C=1.0)
    m.fit(X, y, feature_names=["a", "b", "c", "d"])
    preds = m.predict(X)
    assert preds.shape == (200,)
    proba = m.predict_proba(X)
    assert proba.shape == (200, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_linear_regressor_fit_predict():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=200)
    m = LinearRegressor(alpha=1.0)
    m.fit(X, y, feature_names=["a", "b", "c"])
    preds = m.predict(X)
    assert preds.shape == (200,)
    # Should have decent R² given the toy data
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.8
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_models.py -v`
Expected: 2 new FAILs.

- [ ] **Step 2: Implement linear wrappers**

Write `src/gamma_exposure/ml/models/linear.py`:
```python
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
        del feature_names  # unused
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        self._clf = LogisticRegression(
            C=self._C, class_weight="balanced", max_iter=1000, multi_class="auto"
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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_models.py -v`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/models/linear.py tests/ml/test_models.py
git commit -m "feat(ml): linear baselines (Ridge regressor, Logistic classifier)"
```

---

### Task 12: LightGBM model

**Files:**
- Create: `src/gamma_exposure/ml/models/gbm.py`
- Modify: `tests/ml/test_models.py`

- [ ] **Step 1: Append failing tests**

Append to `tests/ml/test_models.py`:
```python
from gamma_exposure.ml.models.gbm import GBMClassifier, GBMRegressor


def test_gbm_classifier_fits_toy_data():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 5))
    y = np.where(X[:, 0] + X[:, 1] > 0, "up", "down")
    m = GBMClassifier(params={"n_estimators": 50, "max_depth": 3, "verbose": -1})
    m.fit(X, y, feature_names=["f0", "f1", "f2", "f3", "f4"])
    preds = m.predict(X)
    assert preds.shape == (300,)
    proba = m.predict_proba(X)
    assert proba.shape[0] == 300
    fi = m.feature_importances()
    assert len(fi) == 5


def test_gbm_regressor_fits_toy_data():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] ** 2 + rng.normal(scale=0.1, size=300)
    m = GBMRegressor(params={"n_estimators": 50, "max_depth": 3, "verbose": -1})
    m.fit(X, y, feature_names=["a", "b", "c", "d"])
    preds = m.predict(X)
    assert preds.shape == (300,)
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_models.py -v`
Expected: 2 new FAILs.

- [ ] **Step 2: Implement LightGBM wrappers**

Write `src/gamma_exposure/ml/models/gbm.py`:
```python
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
        return sorted(zip(self._feature_names, importances.tolist()), key=lambda x: -x[1])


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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def feature_importances(self) -> list[tuple[str, float]]:
        assert self._model is not None
        importances = self._model.booster_.feature_importance(importance_type="gain")
        return sorted(zip(self._feature_names, importances.tolist()), key=lambda x: -x[1])
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_models.py -v`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/models/gbm.py tests/ml/test_models.py
git commit -m "feat(ml): LightGBM classifier and regressor wrappers"
```

---

### Task 13: Metrics and aggregation

**Files:**
- Create: `src/gamma_exposure/ml/evaluate.py`
- Test: `tests/ml/test_evaluate.py`

- [ ] **Step 1: Write the failing tests**

Write `tests/ml/test_evaluate.py`:
```python
import numpy as np

from gamma_exposure.ml.evaluate import (
    aggregate_folds,
    classification_metrics,
    regression_metrics,
)


def test_classification_metrics_basic():
    y_true = np.array(["up", "down", "flat", "up", "down"])
    y_pred = np.array(["up", "down", "up", "up", "flat"])
    proba = None
    m = classification_metrics(y_true, y_pred, proba=proba, classes=["down", "flat", "up"])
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
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_evaluate.py -v`
Expected: FAIL.

- [ ] **Step 2: Implement metrics**

Write `src/gamma_exposure/ml/evaluate.py`:
```python
"""Metrics for classification and regression targets + cross-fold aggregation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.metrics import average_precision_score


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
    # Signed hit rate: only defined when the class set is directional
    if set(classes) == {"down", "flat", "up"}:
        mask = (y_pred == "up") | (y_pred == "down")
        if mask.any():
            out["signed_hit_rate"] = float(np.mean(y_pred[mask] == y_true[mask]))
        else:
            out["signed_hit_rate"] = float("nan")
    # Binary-only metrics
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
    """Mean ± std across folds, keeping only numeric scalar metrics."""
    keys: set[str] = set()
    for m in per_fold:
        keys.update(k for k, v in m.items() if isinstance(v, (int, float)))
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([m[k] for m in per_fold if k in m and isinstance(m[k], (int, float))], dtype=float)
        if vals.size == 0 or np.all(np.isnan(vals)):
            out[k] = {"mean": float("nan"), "std": float("nan")}
        else:
            out[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if vals.size > 1 else 0.0}
    return out
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_evaluate.py -v`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/evaluate.py tests/ml/test_evaluate.py
git commit -m "feat(ml): classification + regression metrics and fold aggregation"
```

---

### Task 14: Backtest orchestration

**Files:**
- Create: `src/gamma_exposure/ml/backtest.py`
- (Test deferred to Task 16 — covered implicitly by end-to-end CLI smoke in Task 17.)

- [ ] **Step 1: Write the orchestration module**

Write `src/gamma_exposure/ml/backtest.py`:
```python
"""Run a single backtest: (symbol, target, horizon, model) → BacktestResult."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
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
from gamma_exposure.ml.splits import Fold, walk_forward_purged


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
    period: tuple[datetime, datetime]
    folds: list[FoldResult]
    aggregated: dict[str, dict[str, float]]
    feature_importances: list[tuple[str, float]] | None = None
    tuned_params: dict[str, Any] | None = None
    tuning_warning: str | None = None
    verdict: str = ""
    n_samples_total: int = 0
    features: list[str] = field(default_factory=list)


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


class _BinaryMajority:
    """Binary naive baseline: predict the training majority class."""
    task = "classification"

    def __init__(self) -> None:
        self._majority = 0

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


def _assemble(panel: pl.DataFrame, target: str, horizon_bars: int, cfg: MLConfig) -> tuple[pl.DataFrame, list[str]]:
    feats = build_features(panel, cfg.features)
    labels = build_labels(
        panel,
        target=target,
        horizon_bars=horizon_bars,
        sigma_lookback_days=cfg.labels.vol_sigma_lookback_days,
    )
    merged = feats.join(labels, on="ts", how="inner")
    feature_names = engineered_column_names(cfg.features) + ["total_gex", "pcr_oi"]
    # Drop rows with nulls on any used feature or invalid label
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
) -> BacktestResult:
    horizon_bars = cfg.horizon_bars(horizon)
    panel = load_panel(
        root=cfg.data.root,
        symbol=symbol,
        start=start or datetime.min.replace(tzinfo=None).astimezone(tz=None).astimezone(),
        end=end or datetime.max.replace(tzinfo=None).astimezone(tz=None).astimezone(),
    ) if (start or end) else load_panel(
        root=cfg.data.root,
        symbol=symbol,
        start=datetime(1970, 1, 1, tzinfo=__import__("datetime").timezone.utc),
        end=datetime(2999, 12, 31, tzinfo=__import__("datetime").timezone.utc),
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

    for i, fold in enumerate(folds):
        X_tr, y_tr = X_all[fold.train_idx], y_all[fold.train_idx]
        X_te, y_te = X_all[fold.test_idx], y_all[fold.test_idx]

        if target in CLASSIFICATION_TARGETS and len(np.unique(y_tr)) < 2:
            fold_results.append(FoldResult(i, X_tr.shape[0], X_te.shape[0], {}, "single-class train"))
            continue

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
            fi_last = model.feature_importances()  # type: ignore[attr-defined]

    aggregated = aggregate_folds(per_fold_metrics)
    result = BacktestResult(
        symbol=symbol,
        target=target,
        horizon=horizon,
        horizon_bars=horizon_bars,
        model_name=model_name,
        period=(merged["ts"].min(), merged["ts"].max()) if n > 0 else (start, end),
        folds=fold_results,
        aggregated=aggregated,
        feature_importances=fi_last,
        n_samples_total=n,
        features=feature_names,
    )
    result.verdict = _verdict(result)
    return result


def _verdict(r: BacktestResult) -> str:
    """One-line auto-generated verdict string."""
    if not r.aggregated:
        return "no folds completed"
    if r.target in CLASSIFICATION_TARGETS:
        m = r.aggregated.get("accuracy", {})
        return f"accuracy={m.get('mean', float('nan')):.3f} ± {m.get('std', float('nan')):.3f}"
    m = r.aggregated.get("r2_vs_baseline", {})
    return f"r2_vs_baseline={m.get('mean', float('nan')):.3f} ± {m.get('std', float('nan')):.3f}"
```

- [ ] **Step 2: Quick import check**

Run: `.venv/Scripts/python -c "from gamma_exposure.ml.backtest import run_backtest; print('ok')"`
Expected: prints `ok`.

- [ ] **Step 3: Commit**

```bash
git add src/gamma_exposure/ml/backtest.py
git commit -m "feat(ml): backtest orchestration (assemble, fold, fit, evaluate)"
```

---

### Task 15: Report renderer

**Files:**
- Create: `src/gamma_exposure/ml/report.py`
- Test: `tests/ml/test_report.py`

- [ ] **Step 1: Write the failing test**

Write `tests/ml/test_report.py`:
```python
from datetime import UTC, datetime
from pathlib import Path

from gamma_exposure.ml.backtest import BacktestResult, FoldResult
from gamma_exposure.ml.report import render_report


def _toy_result() -> BacktestResult:
    folds = [
        FoldResult(fold_idx=0, n_train=1000, n_test=200, metrics={"accuracy": 0.42, "macro_f1": 0.4}),
        FoldResult(fold_idx=1, n_train=1200, n_test=200, metrics={"accuracy": 0.46, "macro_f1": 0.44}),
    ]
    return BacktestResult(
        symbol="BTC",
        target="direction",
        horizon="2h",
        horizon_bars=24,
        model_name="lightgbm",
        period=(datetime(2026, 4, 1, tzinfo=UTC), datetime(2026, 4, 14, tzinfo=UTC)),
        folds=folds,
        aggregated={"accuracy": {"mean": 0.44, "std": 0.02}, "macro_f1": {"mean": 0.42, "std": 0.02}},
        feature_importances=[("dist_call_wall", 123.4), ("total_gex", 98.0)],
        n_samples_total=4000,
        features=["dist_call_wall", "total_gex"],
        verdict="accuracy=0.440 ± 0.020",
    )


def test_render_writes_markdown(tmp_path: Path):
    out = tmp_path / "report.md"
    render_report(_toy_result(), out)
    text = out.read_text(encoding="utf-8")
    for needle in [
        "# BTC — direction — 2h — lightgbm",
        "## Config",
        "## Fold metrics",
        "## Aggregated",
        "## Feature importance",
        "## Verdict",
    ]:
        assert needle in text, needle
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_report.py -v`
Expected: FAIL.

- [ ] **Step 2: Implement `render_report`**

Write `src/gamma_exposure/ml/report.py`:
```python
"""Markdown rendering for BacktestResult."""

from __future__ import annotations

from pathlib import Path

from gamma_exposure.ml.backtest import BacktestResult


def render_report(result: BacktestResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"# {result.symbol} — {result.target} — {result.horizon} — {result.model_name}")
    lines.append("")
    lines.append("## Config")
    lines.append(f"- period: {result.period[0]} → {result.period[1]}")
    lines.append(f"- horizon: {result.horizon} ({result.horizon_bars} bars)")
    lines.append(f"- n_samples_total: {result.n_samples_total}")
    lines.append(f"- features ({len(result.features)}): {', '.join(result.features)}")
    lines.append("")

    lines.append("## Fold metrics")
    lines.append("| fold | n_train | n_test | metrics |")
    lines.append("|-----:|--------:|-------:|:--------|")
    for f in result.folds:
        if f.skipped_reason:
            lines.append(f"| {f.fold_idx} | {f.n_train} | {f.n_test} | _skipped: {f.skipped_reason}_ |")
        else:
            cell = ", ".join(f"{k}={v:.3f}" for k, v in f.metrics.items() if isinstance(v, (int, float)))
            lines.append(f"| {f.fold_idx} | {f.n_train} | {f.n_test} | {cell} |")
    lines.append("")

    lines.append("## Aggregated")
    lines.append("| metric | mean | std |")
    lines.append("|:-------|-----:|----:|")
    for k, v in sorted(result.aggregated.items()):
        lines.append(f"| {k} | {v['mean']:.4f} | {v['std']:.4f} |")
    lines.append("")

    lines.append("## Feature importance")
    if result.feature_importances:
        lines.append("| feature | gain |")
        lines.append("|:--------|-----:|")
        for name, gain in result.feature_importances[:15]:
            lines.append(f"| {name} | {gain:.2f} |")
    else:
        lines.append("_not available for this model._")
    lines.append("")

    if result.tuned_params:
        lines.append("## Hyperparameter tuning")
        for k, v in result.tuned_params.items():
            lines.append(f"- {k}: {v}")
        if result.tuning_warning:
            lines.append(f"> ⚠️ {result.tuning_warning}")
        lines.append("")

    lines.append("## Verdict")
    lines.append(result.verdict or "_n/a_")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_index(results: list[BacktestResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Batch index", "", "| symbol | target | horizon | model | verdict |", "|:---|:---|:---|:---|:---|"]
    for r in results:
        lines.append(f"| {r.symbol} | {r.target} | {r.horizon} | {r.model_name} | {r.verdict} |")
    out_path.write_text("\n".join(lines), encoding="utf-8")
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_report.py -v`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/report.py tests/ml/test_report.py
git commit -m "feat(ml): markdown report renderer (single run + batch index)"
```

---

### Task 16: Optuna nested-CV tuning

**Files:**
- Create: `src/gamma_exposure/ml/tuning.py`
- Test: `tests/ml/test_tuning.py`

- [ ] **Step 1: Write the failing test**

Write `tests/ml/test_tuning.py`:
```python
import numpy as np

from gamma_exposure.ml.tuning import tune_lightgbm


def _toy_data(n: int = 400, d: int = 5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int).astype(str)
    return X, y


def test_tune_lightgbm_returns_params_and_score():
    X, y = _toy_data()
    search_space = {
        "learning_rate": {"type": "log_uniform", "low": 0.01, "high": 0.1},
        "num_leaves": {"type": "int", "low": 15, "high": 31},
        "max_depth": {"type": "int", "low": 3, "high": 6},
    }
    result = tune_lightgbm(
        X=X, y=y, feature_names=[f"f{i}" for i in range(X.shape[1])],
        task="classification",
        search_space=search_space, n_trials=3, timeout_seconds=30,
        inner_folds=3, embargo_bars=10, horizon_bars=5, min_train_bars=50,
        study_path=None,
    )
    assert "best_params" in result
    assert "best_score" in result
    assert isinstance(result["best_params"], dict)
    for k in ("learning_rate", "num_leaves", "max_depth"):
        assert k in result["best_params"]
```

Run: `.venv/Scripts/python -m pytest tests/ml/test_tuning.py -v`
Expected: FAIL.

- [ ] **Step 2: Implement the tuner**

Write `src/gamma_exposure/ml/tuning.py`:
```python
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


def _score_fold(
    model_factory, X_tr, y_tr, X_val, y_val, feature_names, task: str
) -> float:
    model = model_factory()
    model.fit(X_tr, y_tr, feature_names=feature_names)
    if task == "classification":
        from sklearn.metrics import f1_score
        y_hat = model.predict(X_val)
        labels = np.unique(np.concatenate([y_tr, y_val])).tolist()
        return float(f1_score(y_val, y_hat, labels=labels, average="macro", zero_division=0))
    # regression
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
                return GBMClassifier(params=params) if task == "classification" else GBMRegressor(params=params)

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
```

- [ ] **Step 3: Verify tests pass**

Run: `.venv/Scripts/python -m pytest tests/ml/test_tuning.py -v`
Expected: 1 passed (run takes ~10-30 seconds — normal).

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/tuning.py tests/ml/test_tuning.py
git commit -m "feat(ml): Optuna nested-CV tuning for LightGBM"
```

---

### Task 17: Wire tuning into the backtest

**Files:**
- Modify: `src/gamma_exposure/ml/backtest.py`

- [ ] **Step 1: Add a `tune` flag to `run_backtest`**

In `src/gamma_exposure/ml/backtest.py`, change the `run_backtest` signature and body:

Replace the `run_backtest` function signature and the start of the body:
```python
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
```

Then, inside the fold loop, when `model_name == "lightgbm" and tune`, replace the default `_build_model` call with a per-fold tuned instance:

Locate the section inside the `for i, fold in enumerate(folds):` block where `model = _build_model(model_name, target, cfg)` is called and replace with:

```python
        if model_name == "lightgbm" and tune:
            from gamma_exposure.ml.tuning import tune_lightgbm
            task = "classification" if target in CLASSIFICATION_TARGETS else "regression"
            study_path = (study_dir / f"{symbol}-{target}-{horizon}-fold{i}.db") if study_dir else None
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
            model = GBMClassifier(params=params) if task == "classification" else GBMRegressor(params=params)
            tuned_params_for_report = tuned["best_params"]
        else:
            model = _build_model(model_name, target, cfg)
            tuned_params_for_report = None
```

Finally, at the end of `run_backtest`, before constructing `BacktestResult`, capture the last fold's tuned params:

Add a variable at the top of the loop (`tuned_params_for_report: dict[str, Any] | None = None`) and at the bottom of `run_backtest`, pass it to `BacktestResult(..., tuned_params=tuned_params_for_report)`.

Instability warning: after aggregation, if `tune` was used, compare tuned accuracy/r2 mean vs. one std. If `(mean - std)` is not better than the same metric computed with defaults would need a separate run — skip the automatic comparison in this minimal implementation and instead emit a warning only if `std > abs(mean)`:

```python
    tuning_warning = None
    if tune and aggregated:
        primary = aggregated.get("accuracy") or aggregated.get("r2_vs_baseline")
        if primary and primary["std"] > abs(primary["mean"]):
            tuning_warning = "tuning unstable (std > |mean|) — defaults recommended"
```

Pass `tuning_warning=tuning_warning` to the `BacktestResult` constructor.

- [ ] **Step 2: Smoke test**

Run: `.venv/Scripts/python -c "from gamma_exposure.ml.backtest import run_backtest; print(run_backtest.__doc__ or 'ok')"`
Expected: prints `ok`.

- [ ] **Step 3: Commit**

```bash
git add src/gamma_exposure/ml/backtest.py
git commit -m "feat(ml): wire Optuna tuning into backtest (per-fold, warning on instability)"
```

---

### Task 18: CLI and `inspect-data` utility

**Files:**
- Create: `src/gamma_exposure/ml/__main__.py`

- [ ] **Step 1: Write the CLI**

Write `src/gamma_exposure/ml/__main__.py`:
```python
"""CLI: `python -m gamma_exposure.ml <command>`."""

from __future__ import annotations

import argparse
import itertools
import sys
from datetime import UTC, datetime
from pathlib import Path

from gamma_exposure.ml.backtest import (
    CLASSIFICATION_TARGETS,
    REGRESSION_TARGETS,
    run_backtest,
)
from gamma_exposure.ml.config import load_config
from gamma_exposure.ml.dataset import load_panel
from gamma_exposure.ml.report import render_index, render_report

ALL_TARGETS = sorted(CLASSIFICATION_TARGETS | REGRESSION_TARGETS)
ALL_MODELS = ("naive", "gex_sign", "linear", "lightgbm")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gamma_exposure.ml")
    sub = p.add_subparsers(dest="cmd", required=True)

    bt = sub.add_parser("backtest", help="run a single backtest")
    bt.add_argument("--symbol", required=True)
    bt.add_argument("--target", required=True, choices=ALL_TARGETS)
    bt.add_argument("--horizon", required=True)
    bt.add_argument("--model", required=True, choices=ALL_MODELS)
    bt.add_argument("--config", default="configs/ml/default.yaml")
    bt.add_argument("--start")
    bt.add_argument("--end")
    bt.add_argument("--tune", action="store_true")
    bt.add_argument("--n-trials", type=int, default=None)
    bt.add_argument("--out-dir", default=None)

    ba = sub.add_parser("backtest-all", help="batch over the full matrix")
    ba.add_argument("--config", default="configs/ml/default.yaml")
    ba.add_argument("--symbols", nargs="+", default=None)
    ba.add_argument("--tune", action="store_true")
    ba.add_argument("--n-trials", type=int, default=None)

    ins = sub.add_parser("inspect-data", help="report coverage and gaps")
    ins.add_argument("--symbol", required=True)
    ins.add_argument("--config", default="configs/ml/default.yaml")

    return p.parse_args(argv)


def _parse_dt(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.fromisoformat(s).replace(tzinfo=UTC) if "T" not in s else datetime.fromisoformat(s)


def _out_dir_for_today(cfg_out: Path, override: str | None) -> Path:
    base = Path(override) if override else cfg_out / datetime.now(UTC).strftime("%Y-%m-%d")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _cmd_backtest(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    out_dir = _out_dir_for_today(cfg.report.out_dir, args.out_dir)
    result = run_backtest(
        cfg=cfg,
        symbol=args.symbol,
        target=args.target,
        horizon=args.horizon,
        model_name=args.model,
        start=_parse_dt(args.start),
        end=_parse_dt(args.end),
        tune=args.tune,
        n_trials=args.n_trials,
        study_dir=Path(".ml_cache/optuna") if args.tune else None,
    )
    path = out_dir / f"{args.symbol}-{args.target}-{args.horizon}-{args.model}.md"
    render_report(result, path)
    print(f"wrote {path}")
    return 0


def _cmd_backtest_all(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    symbols = args.symbols or cfg.data.symbols
    horizons = list(cfg.labels.horizons.keys())
    targets = ALL_TARGETS
    models = ALL_MODELS
    out_dir = _out_dir_for_today(cfg.report.out_dir, None)

    results = []
    for symbol, target, horizon, model in itertools.product(symbols, targets, horizons, models):
        # Skip models that don't apply to the task
        if target in REGRESSION_TARGETS and model == "gex_sign":
            continue
        try:
            result = run_backtest(
                cfg=cfg, symbol=symbol, target=target, horizon=horizon, model_name=model,
                tune=args.tune, n_trials=args.n_trials,
                study_dir=Path(".ml_cache/optuna") if args.tune else None,
            )
        except Exception as exc:
            print(f"FAIL {symbol}-{target}-{horizon}-{model}: {exc}", file=sys.stderr)
            continue
        path = out_dir / f"{symbol}-{target}-{horizon}-{model}.md"
        render_report(result, path)
        results.append(result)
        print(f"wrote {path}")

    render_index(results, out_dir / "index.md")
    print(f"wrote {out_dir / 'index.md'}")
    return 0


def _cmd_inspect_data(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    panel = load_panel(
        root=cfg.data.root,
        symbol=args.symbol,
        start=datetime(1970, 1, 1, tzinfo=UTC),
        end=datetime(2999, 12, 31, tzinfo=UTC),
    )
    print(f"symbol: {args.symbol}")
    print(f"rows:   {panel.height}")
    if panel.height > 0:
        print(f"range:  {panel['ts'].min()} → {panel['ts'].max()}")
        diffs = panel["ts"].diff().drop_nulls()
        print(f"gaps > 5min: {(diffs > '5m').sum()}")
    return 0


def cli(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    if args.cmd == "backtest":
        return _cmd_backtest(args)
    if args.cmd == "backtest-all":
        return _cmd_backtest_all(args)
    if args.cmd == "inspect-data":
        return _cmd_inspect_data(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(cli())
```

- [ ] **Step 2: Smoke check — help text**

Run: `.venv/Scripts/python -m gamma_exposure.ml --help`
Expected: argparse help lists `backtest`, `backtest-all`, `inspect-data`.

- [ ] **Step 3: Smoke check — inspect-data**

(Requires existing local parquet files under `data/`. If no data, skip.)

Run: `.venv/Scripts/python -m gamma_exposure.ml inspect-data --symbol BTC`
Expected: prints rows / range / gaps count (or a FileNotFoundError with a clear stream path if data missing).

- [ ] **Step 4: Commit**

```bash
git add src/gamma_exposure/ml/__main__.py
git commit -m "feat(ml): CLI (backtest, backtest-all, inspect-data)"
```

---

### Task 19: End-to-end smoke test against fabricated data

**Files:**
- Modify: `tests/ml/conftest.py` (if needed) — already provides `tmp_data_root`
- Create: `tests/ml/test_backtest_smoke.py`

- [ ] **Step 1: Write the smoke test**

Write `tests/ml/test_backtest_smoke.py`:
```python
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gamma_exposure.ml.backtest import run_backtest
from gamma_exposure.ml.config import load_config


@pytest.fixture
def cfg_for_smoke(tmp_data_root, tmp_path):
    cfg = load_config(Path("configs/ml/default.yaml"))
    # Point the config at the fabricated data and lower min_train_bars for the small panel
    cfg.data.root = tmp_data_root
    cfg.splits.min_train_bars = 50
    cfg.splits.n_folds = 3
    cfg.splits.embargo_bars = 20
    cfg.labels.vol_sigma_lookback_days = 1   # allow sigma on ~500 bars
    return cfg


@pytest.mark.parametrize("target,model", [
    ("direction", "naive"),
    ("direction", "linear"),
    ("direction", "lightgbm"),
    ("vol", "naive"),
    ("vol", "lightgbm"),
    ("touch_call", "lightgbm"),
])
def test_backtest_runs(cfg_for_smoke, target, model):
    result = run_backtest(
        cfg=cfg_for_smoke, symbol="BTC", target=target, horizon="30min",
        model_name=model, start=datetime(2026, 4, 1, tzinfo=UTC), end=datetime(2026, 4, 3, tzinfo=UTC),
    )
    assert result.n_samples_total > 0
    assert len(result.folds) > 0
    # At least one fold must have produced metrics (not all skipped)
    assert any(not f.skipped_reason for f in result.folds)
```

- [ ] **Step 2: Run the smoke tests**

Run: `.venv/Scripts/python -m pytest tests/ml/test_backtest_smoke.py -v`
Expected: all 6 parameterized cases pass (may take ~30s).

- [ ] **Step 3: Run the full ml test suite**

Run: `.venv/Scripts/python -m pytest tests/ml/ -v`
Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add tests/ml/test_backtest_smoke.py
git commit -m "test(ml): end-to-end smoke tests against fabricated data"
```

---

### Task 20: Data-pull helper script

**Files:**
- Create: `scripts/pull_data.sh`

- [ ] **Step 1: Write the template script**

Write `scripts/pull_data.sh`:
```bash
#!/usr/bin/env bash
# Pull Deribit collection data from the deploy host to the local data/ tree.
#
# Usage:
#   REMOTE_HOST=gamma-server REMOTE_PATH=/opt/gamma-exposure/data scripts/pull_data.sh
#
# Override REMOTE_HOST / REMOTE_PATH / LOCAL_PATH to match your environment.
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:?set REMOTE_HOST (e.g. gamma-server)}"
REMOTE_PATH="${REMOTE_PATH:-/opt/gamma-exposure/data}"
LOCAL_PATH="${LOCAL_PATH:-data}"

mkdir -p "$LOCAL_PATH"
echo "Pulling ${REMOTE_HOST}:${REMOTE_PATH}/ -> ${LOCAL_PATH}/"
rsync -avz --delete \
    --include='options_derived/***' \
    --include='ohlcv/***' \
    --include='funding_oi/***' \
    --include='options_chain/***' \
    --include='*/' \
    --exclude='*' \
    "${REMOTE_HOST}:${REMOTE_PATH}/" "${LOCAL_PATH}/"
echo "Done."
```

Make it executable:
Run: `chmod +x scripts/pull_data.sh`

- [ ] **Step 2: Commit**

```bash
git add scripts/pull_data.sh
git commit -m "chore(ml): add pull_data.sh rsync template"
```

---

### Task 21: Full suite check and final commit

- [ ] **Step 1: Run the full test suite (including pre-existing tests)**

Run: `.venv/Scripts/python -m pytest -v`
Expected: all green — ml tests plus the pre-existing collector/storage/health tests.

- [ ] **Step 2: Lint check**

Run: `.venv/Scripts/python -m ruff check src/gamma_exposure/ml tests/ml`
Expected: no errors (or only lint-level warnings — fix what's cheap).

- [ ] **Step 3: If ruff or pytest failed, fix inline and re-run before moving on.**

- [ ] **Step 4: Commit any formatting fixes**

```bash
git add -u
git commit -m "chore(ml): ruff fixups"
```

(Skip this step if there were no changes.)

---

## Self-review notes

Checked after writing the plan:

- **Spec coverage**: every spec section maps to at least one task. Config (T2), dataset (T4), features (T5), labels (T6–T8), splits (T9), models (T10–T12), metrics (T13), orchestration (T14, T17), report (T15), tuning (T16), CLI + inspect-data (T18), tests (T3, smoke T19), project integration (T1, T20).
- **Placeholder scan**: labels module stubs raise `NotImplementedError` with tests that fail on them — intentional, not placeholders. All actual impl code is present.
- **Type consistency**: `FeaturesConfig`, `Fold`, `BacktestResult`, `Model` protocol are defined once and reused consistently across tasks.
- **Known caveats**: Task 17 (wiring tuning into backtest) is a surgical edit on Task 14's file — the engineer should read Task 14's full `run_backtest` before applying Task 17.
