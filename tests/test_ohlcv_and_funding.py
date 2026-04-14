"""Tests for OHLCV and funding/OI collector parsers (pure functions)."""

from __future__ import annotations

from datetime import UTC, datetime

from gamma_exposure.collectors.funding_oi import build_funding_row
from gamma_exposure.collectors.ohlcv import build_ohlcv_frame


def test_build_ohlcv_frame_parses_deribit_chart_response() -> None:
    raw = {
        "status": "ok",
        "ticks": [1744545600000, 1744545900000, 1744546200000],
        "open": [100.0, 101.0, 102.0],
        "high": [103.0, 104.0, 105.0],
        "low": [99.0, 100.0, 101.0],
        "close": [101.0, 102.0, 103.0],
        "volume": [10.0, 11.0, 12.0],
    }
    frame = build_ohlcv_frame(raw, symbol="BTC")
    assert frame.height == 3
    assert frame.columns == ["ts", "symbol", "open", "high", "low", "close", "volume"]
    assert frame["close"].to_list() == [101.0, 102.0, 103.0]
    assert frame["symbol"].to_list() == ["BTC", "BTC", "BTC"]


def test_build_ohlcv_frame_empty() -> None:
    raw = {"status": "ok", "ticks": [], "open": [], "high": [], "low": [], "close": [], "volume": []}
    frame = build_ohlcv_frame(raw, symbol="ETH")
    assert frame.height == 0
    assert frame.columns == ["ts", "symbol", "open", "high", "low", "close", "volume"]


def test_build_funding_row_extracts_fields() -> None:
    ticker = {
        "instrument_name": "BTC-PERPETUAL",
        "mark_price": 60000.0,
        "index_price": 59990.0,
        "current_funding": 0.00005,
        "funding_8h": 0.0001,
        "open_interest": 123456.78,
    }
    ts = datetime(2026, 4, 13, 12, 0, tzinfo=UTC)
    row = build_funding_row(ticker, symbol="BTC", ts=ts)
    assert row["ts"] == ts
    assert row["symbol"] == "BTC"
    assert row["mark_price"] == 60000.0
    assert row["current_funding"] == 0.00005
    assert row["funding_8h"] == 0.0001
    assert row["open_interest"] == 123456.78
