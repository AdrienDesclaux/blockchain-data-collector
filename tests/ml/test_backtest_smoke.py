from datetime import UTC, datetime
from pathlib import Path

import pytest

from gamma_exposure.ml.backtest import run_backtest
from gamma_exposure.ml.config import load_config


@pytest.fixture
def cfg_for_smoke(tmp_data_root, tmp_path):
    cfg = load_config(Path("configs/ml/default.yaml"))
    cfg.data.root = tmp_data_root
    cfg.splits.min_train_bars = 50
    cfg.splits.n_folds = 3
    cfg.splits.embargo_bars = 20
    cfg.labels.vol_sigma_lookback_days = 1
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
    assert any(not f.skipped_reason for f in result.folds)
