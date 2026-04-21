import polars as pl
import pytest

from gamma_exposure.ml.labels import build_labels


def test_direction_labels_shape(mini_panel):
    out = build_labels(mini_panel, target="direction", horizon_bars=24, sigma_lookback_days=30)
    assert {"ts", "y", "valid"}.issubset(set(out.columns))
    assert out.tail(24)["valid"].to_list() == [False] * 24
    assert out.filter(pl.col("valid"))["y"].len() > 0


def test_direction_labels_no_future_leakage(mini_panel):
    """Labels at rows < N must be identical whether or not rows >= N+horizon are present."""
    horizon = 24
    full = build_labels(mini_panel, target="direction", horizon_bars=horizon, sigma_lookback_days=30)
    truncated = build_labels(mini_panel.head(400), target="direction", horizon_bars=horizon, sigma_lookback_days=30)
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


def test_touch_call_labels_binary(mini_panel):
    out = build_labels(mini_panel, target="touch_call", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    assert set(valid["y"].to_list()).issubset({0, 1})
    assert valid["y"].sum() > 0


def test_touch_put_labels_binary(mini_panel):
    out = build_labels(mini_panel, target="touch_put", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    assert set(valid["y"].to_list()).issubset({0, 1})


def test_touch_labels_use_high_low(mini_panel):
    """touch_call must fire when future high >= call_wall at ts."""
    p = mini_panel.with_columns(pl.col("call_wall").fill_null(0.0)) \
                  .with_columns((pl.col("high") * 0.5).alias("call_wall"))
    out = build_labels(p, target="touch_call", horizon_bars=24, sigma_lookback_days=30)
    valid = out.filter(pl.col("valid"))
    assert (valid["y"] == 1).all()
