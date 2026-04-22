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
    current_funding = rng.normal(0.0001, 0.0002, n_bars)
    funding_8h = current_funding * 8
    open_interest = rng.uniform(5e4, 1e5, n_bars)
    mark_price = close * (1.0 + rng.normal(0, 0.0005, n_bars))
    index_price = close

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
            "current_funding": current_funding,
            "funding_8h": funding_8h,
            "open_interest": open_interest,
            "mark_price": mark_price,
            "index_price": index_price,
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
        ("funding_oi", ["ts", "symbol", "current_funding", "funding_8h", "open_interest", "mark_price", "index_price"]),
    ]:
        for d, df in [("2026-04-01", day1), ("2026-04-02", day2)]:
            outdir = root / stream / "BTC"
            outdir.mkdir(parents=True, exist_ok=True)
            df.select(cols).write_parquet(outdir / f"{d}.parquet")
    return root
