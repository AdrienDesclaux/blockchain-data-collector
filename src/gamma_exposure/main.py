"""CLI entrypoint for the gamma-exposure collector.

Usage:
    python -m gamma_exposure --tick-once   # run a single tick and exit
    python -m gamma_exposure --run         # start the 5-min scheduler (forever)
    python -m gamma_exposure --version
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

import gamma_exposure
from gamma_exposure.config import Config
from gamma_exposure.deribit_client import DeribitClient
from gamma_exposure.scheduler import run_tick


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )


async def _run_forever(config: Config) -> None:
    log = structlog.get_logger()
    client = DeribitClient(
        base_url=config.deribit_base_url,
        timeout=config.http_timeout_seconds,
        max_retries=config.http_max_retries,
    )

    scheduler = AsyncIOScheduler(timezone="UTC")

    async def _job() -> None:
        try:
            await run_tick(client, config)
        except Exception as exc:
            log.error("tick.unhandled_error", error=str(exc))

    minute_expr = ",".join(
        str(m) for m in range(0, 60, config.snapshot_cadence_minutes)
    )
    scheduler.add_job(
        _job,
        CronTrigger(minute=minute_expr, second=5, timezone="UTC"),
        id="gex_tick",
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    log.info("scheduler.started", cadence_minutes=config.snapshot_cadence_minutes)

    try:
        # Run forever; Ctrl-C / SIGTERM exits
        while True:
            await asyncio.sleep(3600)
    finally:
        scheduler.shutdown(wait=False)
        await client.close()


async def _tick_once(config: Config) -> None:
    async with DeribitClient(
        base_url=config.deribit_base_url,
        timeout=config.http_timeout_seconds,
        max_retries=config.http_max_retries,
    ) as client:
        await run_tick(client, config)


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gamma-exposure")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--tick-once", action="store_true",
                        help="run one tick immediately and exit")
    parser.add_argument("--run", action="store_true",
                        help="start the 5-min scheduler (runs forever)")
    args = parser.parse_args(argv)

    if args.version:
        print(gamma_exposure.__version__)
        return 0

    _configure_logging()
    config = Config.from_env()
    config.data_root.mkdir(parents=True, exist_ok=True)

    if args.tick_once:
        asyncio.run(_tick_once(config))
        return 0
    if args.run:
        asyncio.run(_run_forever(config))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(cli())
