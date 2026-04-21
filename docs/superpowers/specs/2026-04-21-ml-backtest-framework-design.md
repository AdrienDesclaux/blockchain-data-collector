# ML Backtest Framework — Design

**Date**: 2026-04-21
**Status**: Approved design, pending spec review
**Owner**: adrien.desclaux94@gmail.com

## Context

The `gamma-exposure` project collects Deribit BTC/ETH data every 5 minutes: options chain, derived GEX features (total_gex, zero_gamma, max_pain, call_wall, put_wall, pcr_oi, …), OHLCV spot, funding and perp OI. After ~2 weeks of continuous collection, roughly 4,000 snapshots per symbol are available on the deployment server.

The goal is to explore whether any predictive signal exists in this positioning data. Given the small sample size, deep learning is off the table and aggressive hyperparameter tuning is risky. The right deliverable is a **reproducible multi-target backtest framework**, not a production model: a bench that can evaluate several prediction targets with the same feature pipeline and surface which combinations (if any) beat naive baselines.

## Goals and non-goals

**Goals**
- Benchmark four prediction targets (direction, realized volatility, call-wall touch, put-wall touch) across four horizons (30min, 2h, 8h, 24h) on BTC and ETH.
- Produce diff-able markdown reports per run and a consolidated index per batch.
- Honest out-of-sample evaluation via walk-forward purged cross-validation with embargo.
- Optional hyperparameter tuning via Optuna with nested CV, guarded against unstable gains.

**Non-goals (phase 1)**
- Live trading, PnL simulation with execution costs, slippage, or position sizing.
- Enriched features from the raw options chain (skew, GEX per maturity, Herfindahl). Deferred to phase 2.
- Deep learning models, transformer variants, or any non-tabular approach.
- Automated model deployment or inference scheduling.

## Environment and data

- Development and training run locally on Windows (pwsh/bash). Data is pulled from the server into `data/` via rsync/scp (helper script `scripts/pull_data.sh`, template to be provided).
- Source data already produced by the existing pipeline:
  - `data/options_derived/{BTC,ETH}/YYYY-MM-DD.parquet` — 9 scalar features per 5min tick.
  - `data/ohlcv/{BTC,ETH}/YYYY-MM-DD.parquet` — spot candles.
  - `data/funding_oi/{BTC,ETH}/YYYY-MM-DD.parquet` — funding rate and perp open interest.
- No modifications to collectors, scheduler, storage, or existing GEX features. The ML package is strictly a consumer.

## Architecture

New isolated sub-package `src/gamma_exposure/ml/`. New runtime dependencies added to `pyproject.toml`: `scikit-learn>=1.4`, `lightgbm>=4.3`, `optuna>=3.5`, `pyyaml>=6.0`.

End-to-end flow:

```
data/ (parquet)
  ├── options_derived/{BTC,ETH}/*.parquet   (feature source)
  ├── ohlcv/{BTC,ETH}/*.parquet             (labels + returns)
  └── funding_oi/{BTC,ETH}/*.parquet        (features)
            ▼
[ml.dataset]   join + align on tick_ts → single panel per symbol
            ▼
[ml.features]  derived features (Δ, ratios, lags, realized vol)
            ▼
[ml.labels]    target-specific y (direction / vol / wall_touch)
            ▼
[ml.splits]    walk-forward purged + embargo → list of (train_idx, test_idx)
            ▼
[ml.models]    naive + linear + LightGBM, shared Model protocol
            ▼
[ml.tuning]    optional Optuna nested CV for LightGBM HP search
            ▼
[ml.evaluate]  per-fold metrics, aggregated, feature importance
            ▼
[ml.report]    reports/ml/YYYY-MM-DD/<symbol>-<target>-<horizon>-<model>.md
```

Isolation and interfaces: each module has one responsibility and communicates through polars DataFrames or numpy arrays (for `models`, matching the scikit-learn contract). The only modules with I/O are `dataset` (reads parquet) and `report` (writes markdown).

## Modules and interfaces

```
src/gamma_exposure/ml/
├── __init__.py
├── __main__.py          # CLI entrypoint (argparse)
├── dataset.py           # load_panel(symbol, start, end) -> pl.DataFrame
├── features.py          # build_features(panel) -> pl.DataFrame
├── labels.py            # build_labels(panel, target, horizon) -> pl.DataFrame
├── splits.py            # walk_forward_purged(ts, n_folds, embargo, horizon)
├── models/
│   ├── __init__.py
│   ├── base.py          # Model protocol: fit, predict, predict_proba
│   ├── naive.py         # persistence, GEX-sign heuristic
│   ├── linear.py        # Ridge / LogisticRegression wrappers
│   └── gbm.py           # LightGBM wrapper (classification + regression)
├── tuning.py            # Optuna nested CV driver
├── evaluate.py          # metrics + aggregation
├── report.py            # markdown rendering from BacktestResult
└── backtest.py          # orchestration
```

Key signatures:

- `dataset.load_panel(symbol: str, start: datetime, end: datetime) -> pl.DataFrame` — returns a panel joined on the 5min grid with explicit gaps (no hidden forward-fill).
- `features.build_features(panel: pl.DataFrame) -> pl.DataFrame` — deterministic, pure, appends ~25 derived columns.
- `labels.build_labels(panel, target, horizon) -> pl.DataFrame` — returns `ts × y × valid`; `valid=false` where the forward window exceeds the panel.
- `splits.walk_forward_purged(ts, n_folds, embargo_bars, horizon_bars) -> list[Fold]` — expanding-window train, purged of samples whose label overlaps the test window.
- `models.Model` protocol: `fit(X, y)`, `predict(X)`, `predict_proba(X)` (classification only). LightGBM, linear, naive all conform.
- `backtest.run(symbol, target, horizon, model_name, *, tune: bool = False) -> BacktestResult`.
- `report.render(result, out_path)`.

## Feature scope (phase 1, minimal)

Source: the 9 scalars from `options_derived` + OHLCV + funding/OI.

Derived features added by `features.build_features`:
- Spot-to-wall distances in percent: `(spot - call_wall) / spot`, `(spot - put_wall) / spot`, `(spot - zero_gamma) / spot`, `(spot - max_pain) / spot`.
- Δ features on 1h and 4h windows (12 and 48 bars): `Δtotal_gex`, `Δpcr_oi`, `Δzero_gamma`, `Δcall_wall`, `Δput_wall`.
- Lagged returns: `ret_5m`, `ret_30m`, `ret_1h`, `ret_4h` computed from close.
- Lagged realized vol: stdev of 5min log-returns over 2h and 24h rolling windows.
- Funding and perp OI at `ts`, plus 1h Δ of each.

Total ≈ 25–30 features. The samples/features ratio stays ≥ 100 at 4,000 rows.

## Labels

All labels are computed from the 5min grid. Let `H` be the horizon in 5min bars (30min=6, 2h=24, 8h=96, 24h=288).

**Direction (3-class classification).**
- `r = log(close[ts+H] / close[ts])`.
- Threshold `σ` = stdev of H-horizon log-returns over the last **30 days** ending at `ts − 1` (rolling, past-only — no leakage).
- `y = up` if `r > 0.5·σ`, `down` if `r < -0.5·σ`, else `flat`. The 0.5 factor targets ~30–40% flat for class balance.

**Realized volatility (regression).**
- `y = stdev` of 5min log-returns over `[ts, ts+H]`, annualized.

**Wall-touch (binary classification, one model per wall).**
- `touch_call`: `y = 1` if `max(high[ts:ts+H]) >= call_wall[ts]`, else 0.
- `touch_put`: `y = 1` if `min(low[ts:ts+H]) <= put_wall[ts]`, else 0.
- Two independent runs, not a multi-label model. At the CLI level these are two distinct `--target` values: `touch_call` and `touch_put`.

**Valid mask.** `y` is defined only when `[ts, ts+H]` is entirely inside the panel. The last H rows per symbol are excluded.

## Validation: walk-forward purged with embargo

- **5 folds**, expanding window (train grows, test is the next ~15% block).
- **Purge**: for each fold, remove from the train set any `ts_train` such that `[ts_train, ts_train+H]` overlaps `[min(ts_test), max(ts_test)+H]`.
- **Embargo**: 1-day gap (288 bars) between the purged train and the test start.
- Parameters live in config, not in code.

Fold sanity is enforced by tests (see `test_splits.py` below): for every fold, no train timestamp must fall within `[ts_test − H, ts_test + H + embargo]`.

## Models

- **Naive baselines**: persistence (next return = last return, mapped to direction class via threshold), GEX-sign heuristic (positive total_gex → predict `flat`/mean-reversion; negative → predict trending in the sign of recent return).
- **Linear baseline**: `Ridge` for regression, `LogisticRegression` with `class_weight=balanced` for classification, both on standardized features.
- **Primary model**: LightGBM. Classification and regression variants via `LGBMClassifier` / `LGBMRegressor`. Conservative default hyperparameters for low-volume data:

```
n_estimators=300, learning_rate=0.05, max_depth=6, num_leaves=31,
min_data_in_leaf=20, reg_alpha=0.1, reg_lambda=0.1.
```

All models conform to the `Model` protocol; they are swappable at the CLI level.

## Hyperparameter tuning (Optuna, optional)

Off by default. Enabled via `--tune --n-trials N`.

**Protocol — nested walk-forward CV.**
- Outer loop: the 5 purged folds above (used for reporting).
- Inner loop: on each outer train set, Optuna runs its own purged walk-forward in **3 sub-folds** to score candidate hyperparameters.
- Best HP from the inner loop is used to refit on the full outer train, then evaluated on the outer test.

**Search space (LightGBM)** — conservative, defined in YAML:

```
learning_rate:     log-uniform [0.01, 0.1]
num_leaves:        int-uniform [15, 63]
max_depth:         int-uniform [3, 8]
min_data_in_leaf:  int-log     [10, 100]
reg_alpha:         log-uniform [1e-3, 1.0]
reg_lambda:        log-uniform [1e-3, 1.0]
feature_fraction:  uniform     [0.6, 1.0]
bagging_fraction:  uniform     [0.6, 1.0]
```

**Sampler/pruner**: default TPE sampler, `MedianPruner` to stop underperforming trials. Timeout per run: 600s (configurable).

**Persistence**: each study is written to `.ml_cache/optuna/<run>.db` (SQLite) for reproducibility and post-hoc inspection.

**Instability guard**: if the tuned HP does not beat default HP by at least 1 standard deviation on the outer test, the report emits a `tuning-unstable` warning and recommends falling back to defaults.

## Metrics

**Direction (3 classes)**: accuracy, balanced accuracy, macro-F1, confusion matrix, and a signed hit rate (fraction of non-flat predictions whose predicted sign matches the realized sign). Baselines: majority class (~33%) and persistence.

**Realized vol (regression)**: RMSE, MAE, R² against a "vol = trailing 24h mean" baseline, Spearman rank correlation.

**Wall-touch (binary)**: AUC-ROC, AUC-PR, Brier score, Precision@k on the top-k most confident positives.

**Cross-fold aggregation**: mean ± std across the 5 folds. If std > mean on the primary metric, the run is flagged as unstable in the report.

**Success criterion**: a model is "exploitable" if it beats the best available baseline on the primary metric by at least 1 standard deviation across folds. Stronger tests (Diebold-Mariano) are deferred to phase 2.

## Configuration

Single YAML at `configs/ml/default.yaml`, versioned in git.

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
  naive: {}
  linear:
    classifier: {C: 1.0, class_weight: balanced}
    regressor: {alpha: 1.0}
  lightgbm:
    n_estimators: 300
    learning_rate: 0.05
    max_depth: 6
    num_leaves: 31
    min_data_in_leaf: 20
    reg_alpha: 0.1
    reg_lambda: 0.1

tune:
  n_trials: 50
  timeout_seconds: 600
  search_space:
    learning_rate: {type: log_uniform, low: 0.01, high: 0.1}
    num_leaves: {type: int, low: 15, high: 63}
    max_depth: {type: int, low: 3, high: 8}
    min_data_in_leaf: {type: int_log, low: 10, high: 100}
    reg_alpha: {type: log_uniform, low: 1e-3, high: 1.0}
    reg_lambda: {type: log_uniform, low: 1e-3, high: 1.0}
    feature_fraction: {type: uniform, low: 0.6, high: 1.0}
    bagging_fraction: {type: uniform, low: 0.6, high: 1.0}

report:
  out_dir: reports/ml/
```

## CLI

Single entrypoint: `python -m gamma_exposure.ml <command>`.

Accepted `--target` values: `direction`, `vol`, `touch_call`, `touch_put` (four atomic targets).

**Single run**:
```
python -m gamma_exposure.ml backtest \
    --symbol BTC \
    --target direction \
    --horizon 2h \
    --model lightgbm \
    [--tune --n-trials 50] \
    [--config configs/ml/default.yaml] \
    [--start 2026-04-07] [--end 2026-04-20]
```

**Batch over the full matrix**:
```
python -m gamma_exposure.ml backtest-all [--symbols BTC ETH]
```
Iterates 2 symbols × 4 targets × 4 horizons × 3 models = 96 runs. Writes one report per run plus a consolidated `index.md`.

**Data inspection utility**:
```
python -m gamma_exposure.ml inspect-data --symbol BTC
```
Reports coverage, gaps, snapshot count, date range. Runs cheap — call it before training.

## Outputs

```
reports/ml/
├── 2026-04-21/
│   ├── index.md                       # matrix view: row per run, primary metric + verdict
│   ├── BTC-direction-2h-lightgbm.md
│   ├── BTC-direction-2h-linear.md
│   ├── BTC-direction-2h-naive.md
│   ├── BTC-vol-2h-lightgbm.md
│   └── ...
└── latest/                            # copy of the most recent batch (Windows-safe, not symlink)
```

Each individual report contains:
- **Config**: target, horizon, symbol, model, time range, per-fold sample counts.
- **Metrics**: per-fold table + mean ± std row.
- **Feature importance** (LightGBM only): top 15 by gain.
- **Diagnostic**: confusion matrix (classification) or pred-vs-actual summary (regression), ASCII-only, no images.
- **Hyperparameters** (when `--tune` was used): selected HP + inner-CV score + instability warning if applicable.
- **Verdict**: one auto-generated sentence — "beats / does not beat baseline X on metric Y".

Cached artifacts (gitignored):
```
.ml_cache/
├── panels/<symbol>-<batch_date>.parquet   # joined panel cache
├── predictions/                            # raw per-run predictions for debugging
└── optuna/<run>.db                         # Optuna studies
```

## Error handling

The framework is a research tool, not a service. Exceptions propagate with full stack traces; no generic `try/except` wraps the CLI. Specific cases handled explicitly:

- **Insufficient data for a fold**: when `n_train < splits.min_train_bars`, the fold is marked `skipped` in the report with a reason. If every fold is skipped, the run fails with a clear message ("need ≥X bars, got N").
- **Data gaps**: `load_panel` emits a panel with missing rows visible (no forward-fill). `build_features` propagates nulls. Samples with nulls on used features are dropped before `fit`; counts appear in the report.
- **Missing classes in a training fold** (direction target): the fold logs an error and is skipped.
- **Horizon larger than the test window**: rejected at CLI validation.
- **Optuna timeout**: best trial so far is kept; no failure.
- **Mismatched server-to-local data schema**: `load_panel` fails fast with an explicit error identifying the offending column/file.

## Tests

Under `tests/ml/`, one file per critical module. Fixtures use a fabricated miniature panel (~100 bars) to keep tests fast and deterministic.

- `test_dataset.py` — join correctness, timestamp alignment, gap preservation.
- `test_features.py` — determinism, forward-leak check (Δ features depend only on past bars).
- `test_labels.py` — **critical**: no label uses `close` beyond `t+H`; `valid` correctly masks the last H rows; σ thresholds are computed strictly on past data.
- `test_splits.py` — **critical**: parameterized over horizons; assert no train timestamp lies in `[ts_test − H, ts_test + H + embargo]`.
- `test_models.py` — each model conforms to the `Model` protocol; correct output shapes.
- `test_evaluate.py` — metric values match sklearn references on fixtures.
- `test_report.py` — generated markdown contains all required sections.
- `test_tuning.py` — Optuna study runs end-to-end on the mini fixture with `n_trials=3`, best HP is returned, study is persisted.

No end-to-end integration tests in phase 1.

## Project integration

**Modified files**:
- `pyproject.toml`: add `scikit-learn>=1.4`, `lightgbm>=4.3`, `optuna>=3.5`, `pyyaml>=6.0` to `dependencies`.
- `.gitignore`: add `.ml_cache/` and `reports/ml/` (reports remain manually committable for reference runs).

**New files** (summary):
- `src/gamma_exposure/ml/**` (package described above).
- `configs/ml/default.yaml`.
- `tests/ml/**`.
- `scripts/pull_data.sh` (template).

**Not modified**: collectors, scheduler, storage, existing GEX features.

## Delivery phases

**Phase 1 (this design)**: full framework, default HP + optional `--tune`, four targets, four horizons, two symbols, three models.

**Phase 2 (out of scope here)**: enriched features from raw chain (25-delta skew, GEX per maturity bucket, OI Herfindahl, 0DTE share), per-regime error analysis, realistic trading backtest with costs and slippage.

## Risks

1. **Sample size insufficient** — 4,000 points may produce no statistically significant signal. The framework is designed to reveal this honestly, not to mask it. A batch where every verdict reads "no signal" is a valid outcome.
2. **Subtle leakage** — mitigated by past-only σ thresholds, purged splits, parameterized split tests. Any refactor touching `labels.py` or `splits.py` must keep those tests green.
3. **Optuna lucky peaks** — mitigated by nested CV and the `tuning-unstable` warning.
4. **Server/local data drift** — `load_panel` fails fast on schema mismatch rather than silently dropping columns.
5. **Windows specifics** — `reports/ml/latest/` is a copy, not a symlink, to stay cross-platform.
