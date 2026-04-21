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
