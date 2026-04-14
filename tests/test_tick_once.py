"""Integration test: run one full tick with mocked Deribit HTTP and assert all
four Parquet streams + health log are produced correctly.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl
import pytest
import respx

from gamma_exposure.config import Config
from gamma_exposure.deribit_client import DeribitClient
from gamma_exposure.scheduler import run_tick


BASE = "https://test.deribit.com/api/v2"


def _envelope(result: object) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": 1, "result": result}


def _book_summary(symbol: str) -> list[dict[str, object]]:
    # Two instruments: one call, one put, same strike & expiry
    return [
        {
            "instrument_name": f"{symbol}-26JUN26-70000-C",
            "open_interest": 100.0,
            "mark_price": 0.05,
            "mark_iv": 60.0,  # percent
            "volume": 10.0,
            "underlying_price": 65000.0,
            "estimated_delivery_price": 65000.0,
        },
        {
            "instrument_name": f"{symbol}-26JUN26-70000-P",
            "open_interest": 50.0,
            "mark_price": 0.08,
            "mark_iv": 62.0,
            "volume": 7.0,
            "underlying_price": 65000.0,
            "estimated_delivery_price": 65000.0,
        },
    ]


def _chart_data() -> dict[str, object]:
    # 1776081600000 ms == 2026-04-13 12:00:00 UTC (matches tick_ts used in tests)
    return {
        "status": "ok",
        "ticks": [1776081600000],
        "open": [65000.0],
        "high": [65100.0],
        "low": [64900.0],
        "close": [65050.0],
        "volume": [123.45],
    }


def _perp_ticker(symbol: str) -> dict[str, object]:
    return {
        "instrument_name": f"{symbol}-PERPETUAL",
        "mark_price": 65050.0,
        "index_price": 65040.0,
        "current_funding": 0.00003,
        "funding_8h": 0.00009,
        "open_interest": 456789.0,
    }


@pytest.mark.asyncio
async def test_one_tick_produces_all_streams(tmp_path: Path) -> None:
    config = Config(
        symbols=("BTC", "ETH"),
        data_root=tmp_path,
        deribit_base_url=BASE,
        snapshot_cadence_minutes=5,
        http_timeout_seconds=5.0,
        http_max_retries=1,
        greek_batch_size=10,
    )
    tick_ts = datetime(2026, 4, 13, 12, 0, tzinfo=UTC)

    with respx.mock() as mock:
        mock.get(f"{BASE}/public/get_book_summary_by_currency").mock(
            side_effect=lambda request: httpx.Response(
                200,
                json=_envelope(_book_summary(request.url.params["currency"])),
            )
        )
        mock.get(f"{BASE}/public/get_tradingview_chart_data").respond(
            200, json=_envelope(_chart_data())
        )
        mock.get(f"{BASE}/public/ticker").mock(
            side_effect=lambda request: httpx.Response(
                200,
                json=_envelope(
                    _perp_ticker(
                        request.url.params["instrument_name"].split("-")[0]
                    )
                ),
            )
        )

        client = DeribitClient(base_url=BASE, max_retries=1)
        try:
            results = await run_tick(client, config, tick_ts=tick_ts)
        finally:
            await client.close()

    # Every collector wrote something
    assert results["options_chain:BTC"] == 2
    assert results["options_chain:ETH"] == 2
    assert results["ohlcv:BTC"] == 1
    assert results["ohlcv:ETH"] == 1
    assert results["funding_oi:BTC"] == 1
    assert results["funding_oi:ETH"] == 1

    # All expected Parquet files exist
    for symbol in ("BTC", "ETH"):
        assert (tmp_path / "options_chain" / symbol / "2026-04-13.parquet").exists()
        assert (tmp_path / "options_derived" / symbol / "2026-04-13.parquet").exists()
        assert (tmp_path / "ohlcv" / symbol / "2026-04-13.parquet").exists()
        assert (tmp_path / "funding_oi" / symbol / "2026-04-13.parquet").exists()

    # Derived features have expected columns
    derived = pl.read_parquet(tmp_path / "options_derived" / "BTC" / "2026-04-13.parquet")
    assert derived.height == 1
    assert "total_gex" in derived.columns
    assert "pcr_oi" in derived.columns
    # PCR should be 50/100 = 0.5 given our fixture
    assert derived["pcr_oi"].item(0) == pytest.approx(0.5)

    # Health log has 6 ok rows (3 collectors × 2 symbols)
    health = pl.read_parquet(tmp_path / "collector_runs.parquet")
    assert health.height == 6
    assert (health["status"] == "ok").all()


@pytest.mark.asyncio
async def test_tick_resilient_to_single_collector_failure(tmp_path: Path) -> None:
    """If options_chain fails for one symbol, other collectors still run."""
    config = Config(
        symbols=("BTC",),
        data_root=tmp_path,
        deribit_base_url=BASE,
        snapshot_cadence_minutes=5,
        http_timeout_seconds=5.0,
        http_max_retries=1,
        greek_batch_size=10,
    )
    tick_ts = datetime(2026, 4, 13, 12, 0, tzinfo=UTC)

    with respx.mock() as mock:
        mock.get(f"{BASE}/public/get_book_summary_by_currency").respond(500)
        mock.get(f"{BASE}/public/get_tradingview_chart_data").respond(
            200, json=_envelope(_chart_data())
        )
        mock.get(f"{BASE}/public/ticker").respond(
            200, json=_envelope(_perp_ticker("BTC"))
        )

        client = DeribitClient(base_url=BASE, max_retries=1)
        try:
            results = await run_tick(client, config, tick_ts=tick_ts)
        finally:
            await client.close()

    assert results["options_chain:BTC"] == 0  # failed
    assert results["ohlcv:BTC"] == 1          # ok
    assert results["funding_oi:BTC"] == 1     # ok

    health = pl.read_parquet(tmp_path / "collector_runs.parquet")
    assert health.height == 3
    statuses = dict(zip(health["collector"].to_list(), health["status"].to_list(), strict=True))
    assert statuses["options_chain"] == "fail"
    assert statuses["ohlcv"] == "ok"
    assert statuses["funding_oi"] == "ok"
