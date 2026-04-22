"""Deterministic feature engineering on a joined panel.

Every derived column uses only past/current information. Truncating the panel at
row N yields identical feature values at rows 0..N-1 — enforced by
`test_build_features_no_forward_leak`.
"""

from __future__ import annotations

import polars as pl

from gamma_exposure.ml.config import FeaturesConfig

FEATURE_COLUMNS: tuple[str, ...] = (
    "dist_call_wall", "dist_put_wall", "dist_zero_gamma", "dist_max_pain",
)


def _delta_name(col: str, window: int) -> str:
    return f"delta_{col}_{window}"


def _lag_ret_name(lag: int) -> str:
    return f"ret_{lag}"


def _rv_name(window: int) -> str:
    return f"rv_{window}"


DELTA_SOURCES = (
    "total_gex", "pcr_oi", "zero_gamma_level", "call_wall", "put_wall",
    "current_funding", "open_interest",
)


def build_features(panel: pl.DataFrame, cfg: FeaturesConfig) -> pl.DataFrame:
    """Append derived feature columns to the panel.

    Input columns required: ts, spot_index, close, call_wall, put_wall,
    zero_gamma_level, max_pain, total_gex, pcr_oi, current_funding, open_interest.
    """
    df = panel.sort("ts")

    df = df.with_columns(
        ((pl.col("spot_index") - pl.col("call_wall")) / pl.col("spot_index")).alias("dist_call_wall"),
        ((pl.col("spot_index") - pl.col("put_wall")) / pl.col("spot_index")).alias("dist_put_wall"),
        ((pl.col("spot_index") - pl.col("zero_gamma_level")) / pl.col("spot_index")).alias("dist_zero_gamma"),
        ((pl.col("spot_index") - pl.col("max_pain")) / pl.col("spot_index")).alias("dist_max_pain"),
    )

    for col in DELTA_SOURCES:
        for w in cfg.delta_windows:
            df = df.with_columns(
                (pl.col(col) - pl.col(col).shift(w)).alias(_delta_name(col, w))
            )

    df = df.with_columns(
        (pl.col("close").log() - pl.col("close").shift(1).log()).alias("log_ret_1")
    )
    for lag in cfg.lags:
        df = df.with_columns(
            pl.col("log_ret_1").shift(lag - 1).rolling_sum(window_size=lag).alias(_lag_ret_name(lag))
        )

    for w in cfg.realized_vol_windows:
        df = df.with_columns(
            pl.col("log_ret_1").rolling_std(window_size=w).alias(_rv_name(w))
        )

    return df


def engineered_column_names(cfg: FeaturesConfig) -> list[str]:
    names: list[str] = [
        "dist_call_wall", "dist_put_wall", "dist_zero_gamma", "dist_max_pain",
        "current_funding", "open_interest",
    ]
    for col in DELTA_SOURCES:
        for w in cfg.delta_windows:
            names.append(_delta_name(col, w))
    for lag in cfg.lags:
        names.append(_lag_ret_name(lag))
    for w in cfg.realized_vol_windows:
        names.append(_rv_name(w))
    return names
