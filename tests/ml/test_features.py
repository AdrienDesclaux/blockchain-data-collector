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
    for col in FEATURE_COLUMNS:
        assert full[col].head(common).to_list() == truncated[col].to_list(), col


def test_build_features_columns_present(mini_panel):
    out = build_features(mini_panel, _cfg())
    for col in FEATURE_COLUMNS:
        assert col in out.columns, col


def test_build_features_dist_to_walls(mini_panel):
    out = build_features(mini_panel, _cfg())
    sample = out.select(["spot_index", "call_wall", "dist_call_wall"]).tail(10)
    for row in sample.to_dicts():
        expected = (row["spot_index"] - row["call_wall"]) / row["spot_index"]
        assert abs(row["dist_call_wall"] - expected) < 1e-9
