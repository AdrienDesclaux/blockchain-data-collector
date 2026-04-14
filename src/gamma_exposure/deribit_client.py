"""Thin async HTTP client for the Deribit public REST API.

Handles:
- JSON-RPC envelope unwrap
- Retries with exponential backoff on 429 / 5xx / network errors
- Bounded-concurrency batch calls (for per-instrument greek fetches)
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx


class DeribitError(RuntimeError):
    """Raised when a Deribit call fails after retries, or returns an error envelope."""


_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class DeribitClient:
    def __init__(
        self,
        *,
        base_url: str = "https://www.deribit.com/api/v2",
        timeout: float = 15.0,
        max_retries: int = 3,
        backoff_initial: float = 0.5,
        backoff_max: float = 8.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._max_retries = max(1, max_retries)
        self._backoff_initial = backoff_initial
        self._backoff_max = backoff_max
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> DeribitClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def get(self, method: str, params: dict[str, Any]) -> Any:
        """Call a public Deribit method and return the `result` field."""
        url = f"{self._base_url}/public/{method}"
        last_error: Exception | None = None

        for attempt in range(self._max_retries):
            try:
                resp = await self._client.get(url, params=params)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_error = exc
                await self._backoff(attempt)
                continue

            if resp.status_code in _RETRYABLE_STATUS:
                last_error = DeribitError(
                    f"{method} returned {resp.status_code}: {resp.text[:200]}"
                )
                await self._backoff(attempt)
                continue

            if resp.status_code >= 400:
                raise DeribitError(
                    f"{method} returned {resp.status_code}: {resp.text[:200]}"
                )

            payload = resp.json()
            if "error" in payload:
                err = payload["error"]
                raise DeribitError(
                    f"{method} error: {err.get('message', err)} (code {err.get('code')})"
                )
            return payload.get("result")

        assert last_error is not None
        raise DeribitError(f"{method} failed after {self._max_retries} attempts: {last_error}")

    async def get_many(
        self,
        method: str,
        param_list: list[dict[str, Any]],
        *,
        concurrency: int = 50,
    ) -> list[Any]:
        """Call `method` once per entry in `param_list` with bounded concurrency."""
        sem = asyncio.Semaphore(concurrency)

        async def _one(params: dict[str, Any]) -> Any:
            async with sem:
                return await self.get(method, params)

        return await asyncio.gather(*(_one(p) for p in param_list))

    async def _backoff(self, attempt: int) -> None:
        delay = min(self._backoff_initial * (2**attempt), self._backoff_max)
        await asyncio.sleep(delay)
