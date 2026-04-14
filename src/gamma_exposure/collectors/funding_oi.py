"""Collector for perpetual funding rate + open interest snapshot."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl

from gamma_exposure.deribit_client import DeribitClient


def build_funding_row(
    ticker: dict[str, Any],
    *,
    symbol: str,
    ts: datetime,
) -> dict[str, Any]:
    return {
        "ts": ts,
        "symbol": symbol,
        "current_funding": float(ticker.get("current_funding") or 0.0),
        "funding_8h": float(ticker.get("funding_8h") or 0.0),
        "open_interest": float(ticker.get("open_interest") or 0.0),
        "mark_price": float(ticker.get("mark_price") or 0.0),
        "index_price": float(ticker.get("index_price") or 0.0),
    }


async def fetch_funding_oi(
    client: DeribitClient,
    symbol: str,
    *,
    now: datetime,
) -> pl.DataFrame:
    ticker = await client.get(
        "ticker",
        {"instrument_name": f"{symbol}-PERPETUAL"},
    )
    row = build_funding_row(ticker, symbol=symbol, ts=now)
    return pl.DataFrame([row]).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC"))
    )
