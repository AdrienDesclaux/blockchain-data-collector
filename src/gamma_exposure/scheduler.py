"""Tick orchestration: one call to run all collectors once.

A "tick" = one synchronized snapshot across all streams:
  1. options_chain(BTC) + derived features
  2. options_chain(ETH) + derived features
  3. ohlcv(BTC) + ohlcv(ETH)
  4. funding_oi(BTC) + funding_oi(ETH)

All rows share the same `tick_ts` (aligned to the 5-min boundary). Every
collector's success/failure is recorded in the health log.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import polars as pl
import structlog

from gamma_exposure.collectors.funding_oi import fetch_funding_oi
from gamma_exposure.collectors.ohlcv import fetch_ohlcv
from gamma_exposure.collectors.options_chain import fetch_options_chain
from gamma_exposure.config import Config
from gamma_exposure.deribit_client import DeribitClient
from gamma_exposure.features.gex import compute_features
from gamma_exposure.health import RunRecord, append_run_log
from gamma_exposure.storage.parquet_writer import write_partitioned

log = structlog.get_logger()


def align_to_cadence(now: datetime, cadence_minutes: int) -> datetime:
    """Snap `now` down to the nearest cadence boundary (UTC)."""
    minute = (now.minute // cadence_minutes) * cadence_minutes
    return now.replace(minute=minute, second=0, microsecond=0)


async def run_tick(
    client: DeribitClient,
    config: Config,
    *,
    tick_ts: datetime | None = None,
) -> dict[str, int]:
    """Run one full tick across all symbols and streams.

    Returns a dict mapping each collector key to rows written.
    Never raises: collector failures are logged to the health log.
    """
    if tick_ts is None:
        tick_ts = align_to_cadence(datetime.now(UTC), config.snapshot_cadence_minutes)

    log.info("tick.start", tick_ts=tick_ts.isoformat(), symbols=config.symbols)
    results: dict[str, int] = {}

    for symbol in config.symbols:
        results[f"options_chain:{symbol}"] = await _run_options(
            client, config, symbol, tick_ts
        )
        results[f"ohlcv:{symbol}"] = await _run_ohlcv(client, config, symbol, tick_ts)
        results[f"funding_oi:{symbol}"] = await _run_funding(
            client, config, symbol, tick_ts
        )

    log.info("tick.done", results=results)
    return results


async def _run_options(
    client: DeribitClient, config: Config, symbol: str, tick_ts: datetime
) -> int:
    t0 = time.perf_counter()
    try:
        chain = await fetch_options_chain(client, symbol, now=tick_ts)
        write_partitioned(
            chain,
            root=config.data_root,
            stream="options_chain",
            symbol=symbol,
            key_cols=["ts", "instrument_name"],
        )

        spot = (
            float(chain["underlying_index"].mean()) if chain.height > 0 else 0.0
        )
        feats = compute_features(chain, spot=spot)
        feat_row = {"ts": tick_ts, "symbol": symbol, "spot_index": spot, **feats}
        feat_df = pl.DataFrame([feat_row]).with_columns(
            pl.col("ts").cast(pl.Datetime("us", "UTC"))
        )
        write_partitioned(
            feat_df,
            root=config.data_root,
            stream="options_derived",
            symbol=symbol,
            key_cols=["ts"],
        )

        latency = (time.perf_counter() - t0) * 1000
        append_run_log(
            RunRecord(
                ts=tick_ts,
                collector="options_chain",
                symbol=symbol,
                status="ok",
                rows_written=chain.height,
                latency_ms=latency,
                error=None,
            ),
            root=config.data_root,
        )
        return chain.height
    except Exception as exc:
        latency = (time.perf_counter() - t0) * 1000
        log.error("options_chain.fail", symbol=symbol, error=str(exc))
        append_run_log(
            RunRecord(
                ts=tick_ts,
                collector="options_chain",
                symbol=symbol,
                status="fail",
                rows_written=0,
                latency_ms=latency,
                error=str(exc)[:500],
            ),
            root=config.data_root,
        )
        return 0


async def _run_ohlcv(
    client: DeribitClient, config: Config, symbol: str, tick_ts: datetime
) -> int:
    t0 = time.perf_counter()
    try:
        start = tick_ts - timedelta(minutes=config.snapshot_cadence_minutes)
        df = await fetch_ohlcv(
            client,
            symbol,
            start=start,
            end=tick_ts,
            resolution_minutes=config.snapshot_cadence_minutes,
        )
        write_partitioned(
            df,
            root=config.data_root,
            stream="ohlcv",
            symbol=symbol,
            key_cols=["ts", "symbol"],
        )
        append_run_log(
            RunRecord(
                ts=tick_ts,
                collector="ohlcv",
                symbol=symbol,
                status="ok",
                rows_written=df.height,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=None,
            ),
            root=config.data_root,
        )
        return df.height
    except Exception as exc:
        log.error("ohlcv.fail", symbol=symbol, error=str(exc))
        append_run_log(
            RunRecord(
                ts=tick_ts,
                collector="ohlcv",
                symbol=symbol,
                status="fail",
                rows_written=0,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=str(exc)[:500],
            ),
            root=config.data_root,
        )
        return 0


async def _run_funding(
    client: DeribitClient, config: Config, symbol: str, tick_ts: datetime
) -> int:
    t0 = time.perf_counter()
    try:
        df = await fetch_funding_oi(client, symbol, now=tick_ts)
        write_partitioned(
            df,
            root=config.data_root,
            stream="funding_oi",
            symbol=symbol,
            key_cols=["ts", "symbol"],
        )
        append_run_log(
            RunRecord(
                ts=tick_ts,
                collector="funding_oi",
                symbol=symbol,
                status="ok",
                rows_written=df.height,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=None,
            ),
            root=config.data_root,
        )
        return df.height
    except Exception as exc:
        log.error("funding_oi.fail", symbol=symbol, error=str(exc))
        append_run_log(
            RunRecord(
                ts=tick_ts,
                collector="funding_oi",
                symbol=symbol,
                status="fail",
                rows_written=0,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=str(exc)[:500],
            ),
            root=config.data_root,
        )
        return 0
