"""Tests for deribit_client — mocked with respx."""

from __future__ import annotations

import httpx
import pytest
import respx

from gamma_exposure.deribit_client import DeribitClient, DeribitError


BASE = "https://test.deribit.com/api/v2"


def _envelope(result: object) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": 1, "result": result}


@pytest.mark.asyncio
async def test_get_returns_result_field() -> None:
    client = DeribitClient(base_url=BASE, max_retries=1)
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.get(f"{BASE}/public/ticker").respond(
                200, json=_envelope({"mark_price": 42.0})
            )
            out = await client.get("ticker", {"instrument_name": "BTC-PERPETUAL"})
            assert out == {"mark_price": 42.0}
            assert route.called
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_retries_on_429_then_succeeds() -> None:
    client = DeribitClient(base_url=BASE, max_retries=3, backoff_initial=0.01)
    try:
        with respx.mock() as mock:
            route = mock.get(f"{BASE}/public/ticker").mock(
                side_effect=[
                    httpx.Response(429),
                    httpx.Response(429),
                    httpx.Response(200, json=_envelope({"ok": 1})),
                ]
            )
            out = await client.get("ticker", {})
            assert out == {"ok": 1}
            assert route.call_count == 3
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_retries_on_500_then_succeeds() -> None:
    client = DeribitClient(base_url=BASE, max_retries=3, backoff_initial=0.01)
    try:
        with respx.mock() as mock:
            route = mock.get(f"{BASE}/public/ticker").mock(
                side_effect=[
                    httpx.Response(500),
                    httpx.Response(200, json=_envelope({"ok": 1})),
                ]
            )
            out = await client.get("ticker", {})
            assert out == {"ok": 1}
            assert route.call_count == 2
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_raises_after_max_retries() -> None:
    client = DeribitClient(base_url=BASE, max_retries=2, backoff_initial=0.01)
    try:
        with respx.mock() as mock:
            mock.get(f"{BASE}/public/ticker").respond(500)
            with pytest.raises(DeribitError):
                await client.get("ticker", {})
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_raises_on_error_envelope() -> None:
    client = DeribitClient(base_url=BASE, max_retries=1)
    try:
        with respx.mock() as mock:
            mock.get(f"{BASE}/public/ticker").respond(
                200, json={"jsonrpc": "2.0", "error": {"code": 10, "message": "bad"}}
            )
            with pytest.raises(DeribitError, match="bad"):
                await client.get("ticker", {})
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_get_many_concurrency() -> None:
    client = DeribitClient(base_url=BASE, max_retries=1)
    try:
        with respx.mock() as mock:
            route = mock.get(f"{BASE}/public/ticker").mock(
                side_effect=lambda request: httpx.Response(
                    200,
                    json=_envelope({"name": request.url.params["instrument_name"]}),
                )
            )
            results = await client.get_many(
                "ticker",
                [
                    {"instrument_name": "A"},
                    {"instrument_name": "B"},
                    {"instrument_name": "C"},
                ],
                concurrency=2,
            )
            names = sorted(r["name"] for r in results)
            assert names == ["A", "B", "C"]
            assert route.call_count == 3
    finally:
        await client.close()
