"""Day-partitioned, atomic, idempotent Parquet writer.

Layout: {root}/{stream}/{symbol}/{YYYY-MM-DD}.parquet

Rows are partitioned by the date of their `ts` column. If a partition already
exists, we merge + dedupe on `key_cols`, then write the merged frame atomically
(tmp file + rename).
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import polars as pl


def write_partitioned(
    df: pl.DataFrame,
    *,
    root: Path,
    stream: str,
    symbol: str,
    key_cols: list[str],
) -> int:
    """Write `df` to the day-partitioned Parquet store and return total rows written.

    Requires a `ts` column of a timestamp type.
    """
    if "ts" not in df.columns:
        raise ValueError("input frame must contain a 'ts' column")

    if df.is_empty():
        return 0

    df = df.with_columns(pl.col("ts").dt.date().alias("_part_date"))
    total_written = 0

    for part_date in df["_part_date"].unique().to_list():
        part = df.filter(pl.col("_part_date") == part_date).drop("_part_date")
        target_dir = root / stream / symbol
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{part_date.isoformat()}.parquet"

        if target.exists():
            existing = pl.read_parquet(target)
            merged = pl.concat([existing, part], how="diagonal_relaxed").unique(
                subset=key_cols, keep="last"
            )
        else:
            merged = part

        tmp = target.with_suffix(f".parquet.{uuid.uuid4().hex}.tmp")
        merged.write_parquet(tmp)
        os.replace(tmp, target)
        total_written += int(merged.height) if not target.exists() else int(part.height)

    # Simpler: just count the input rows we persisted (pre-dedupe caller view)
    return int(df.height)
