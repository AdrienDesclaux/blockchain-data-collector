"""Panel loader — joins options_derived + ohlcv + funding_oi on tick_ts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

STREAMS = ("options_derived", "ohlcv", "funding_oi")


def _read_stream(root: Path, stream: str, symbol: str) -> pl.DataFrame:
    shard_dir = root / stream / symbol
    if not shard_dir.exists():
        raise FileNotFoundError(f"missing stream dir: {shard_dir}")
    shards = sorted(shard_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under: {shard_dir}")
    return pl.concat([pl.read_parquet(s) for s in shards], how="vertical_relaxed")


def load_panel(
    root: Path, symbol: str, start: datetime, end: datetime
) -> pl.DataFrame:
    """Load and join all streams for `symbol` between `start` and `end` (inclusive).

    Returns a panel sorted by ts ascending with one row per 5-minute tick that
    appears in options_derived. Rows where ohlcv or funding_oi are missing keep
    null values in the corresponding columns (no forward-fill).
    """
    frames = {s: _read_stream(root, s, symbol) for s in STREAMS}

    panel = frames["options_derived"]
    panel = panel.join(
        frames["ohlcv"].drop("symbol"), on="ts", how="left"
    )
    panel = panel.join(
        frames["funding_oi"].drop("symbol"), on="ts", how="left"
    )

    return (
        panel.filter((pl.col("ts") >= start) & (pl.col("ts") <= end))
        .unique(subset=["ts"], keep="first")
        .sort("ts")
    )
