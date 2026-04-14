"""Collector for 5-minute OHLCV candles on BTC/ETH perpetuals (Deribit).

Uses `/public/get_tradingview_chart_data` which returns arrays-per-field rather
than rows. We normalize to a row-oriented Polars frame.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import polars as pl

from gamma_exposure.deribit_client import DeribitClient


def build_ohlcv_frame(raw: dict[str, Any], *, symbol: str) -> pl.DataFrame:
    """Pure function: turn a chart_data response into a DataFrame."""
    ticks = raw.get("ticks") or []
    rows = [
        {
            "ts": datetime.fromtimestamp(t / 1000, tz=UTC),
            "symbol": symbol,
            "open": float(o),
            "high": float(h),
            "low": float(lo),
            "close": float(c),
            "volume": float(v),
        }
        for t, o, h, lo, c, v in zip(
            ticks,
            raw.get("open") or [],
            raw.get("high") or [],
            raw.get("low") or [],
            raw.get("close") or [],
            raw.get("volume") or [],
            strict=True,
        )
    ]
    if not rows:
        return pl.DataFrame(
            schema={
                "ts": pl.Datetime("us", "UTC"),
                "symbol": pl.Utf8,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
            }
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC"))
    )


async def fetch_ohlcv(
    client: DeribitClient,
    symbol: str,
    *,
    start: datetime,
    end: datetime,
    resolution_minutes: int = 5,
) -> pl.DataFrame:
    raw = await client.get(
        "get_tradingview_chart_data",
        {
            "instrument_name": f"{symbol}-PERPETUAL",
            "start_timestamp": int(start.timestamp() * 1000),
            "end_timestamp": int(end.timestamp() * 1000),
            "resolution": str(resolution_minutes),
        },
    )
    return build_ohlcv_frame(raw, symbol=symbol)
