"""Label builder for the four target families.

All labels are computed with past-only threshold statistics — no forward data
leaks through the sigma estimate, enforced by tests.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl

Target = Literal["direction", "vol", "touch_call", "touch_put"]
KNOWN_TARGETS: tuple[str, ...] = ("direction", "vol", "touch_call", "touch_put")

BARS_PER_DAY = 288


def _forward_log_return(close: pl.Series, horizon_bars: int) -> pl.Series:
    return close.shift(-horizon_bars).log() - close.log()


def _past_sigma_horizon(log_ret_1: pl.Series, horizon_bars: int, lookback_bars: int) -> pl.Series:
    """Rolling stdev of 1-bar log-returns scaled by sqrt(H) — past-only.

    `min_samples` lets sigma fire once a horizon-width of history is available,
    avoiding dead zones when `lookback_bars` exceeds the panel length.
    """
    min_samples = max(2, horizon_bars)
    rolling_std = log_ret_1.rolling_std(window_size=lookback_bars, min_samples=min_samples)
    return rolling_std * np.sqrt(horizon_bars)


def build_labels(
    panel: pl.DataFrame,
    *,
    target: str,
    horizon_bars: int,
    sigma_lookback_days: int,
) -> pl.DataFrame:
    """Return a `ts x y x valid` frame for the requested target."""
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
    raise AssertionError("unreachable")


def _direction_labels(df: pl.DataFrame, horizon_bars: int, lookback_days: int) -> pl.DataFrame:
    lookback_bars = lookback_days * BARS_PER_DAY
    log_ret_1 = df["_log_ret_1"]
    sigma = _past_sigma_horizon(log_ret_1, horizon_bars, lookback_bars)
    fwd = _forward_log_return(df["close"], horizon_bars)

    y: list[str | None] = []
    valid: list[bool] = []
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
    """Realized volatility on [ts, ts+horizon], annualized (sqrt(bars_per_year))."""
    n = df.height
    log_ret = df["_log_ret_1"].to_numpy()
    ts = df["ts"]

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


def _touch_labels(df: pl.DataFrame, horizon_bars: int, wall: str) -> pl.DataFrame:
    n = df.height
    ts = df["ts"]
    if wall == "call":
        wall_series = df["call_wall"].to_numpy()
        series = df["high"].to_numpy()
    elif wall == "put":
        wall_series = df["put_wall"].to_numpy()
        series = df["low"].to_numpy()
    else:
        raise AssertionError(f"unknown wall {wall!r}")

    def cmp(pt: float, w: float) -> bool:
        return pt >= w if wall == "call" else pt <= w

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
