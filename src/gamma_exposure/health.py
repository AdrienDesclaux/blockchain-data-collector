"""Collector run health log.

One row per collector invocation per tick. Append-only, single Parquet file at
the data root. Queryable with DuckDB for uptime monitoring.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class RunRecord:
    ts: datetime
    collector: str
    symbol: str
    status: str  # "ok" | "fail"
    rows_written: int
    latency_ms: float
    error: str | None


_LOG_FILE = "collector_runs.parquet"


def append_run_log(record: RunRecord, *, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    target = root / _LOG_FILE

    new_row = pl.DataFrame([asdict(record)]).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC")),
        pl.col("error").cast(pl.Utf8),
    )

    if target.exists():
        existing = pl.read_parquet(target)
        merged = pl.concat([existing, new_row], how="diagonal_relaxed")
    else:
        merged = new_row

    tmp = target.with_suffix(f".parquet.{uuid.uuid4().hex}.tmp")
    merged.write_parquet(tmp)
    os.replace(tmp, target)
