"""Tests for storage.parquet_writer — atomic, idempotent, day-partitioned writes."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from gamma_exposure.storage.parquet_writer import write_partitioned


def _make_df(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))


def test_first_write_creates_partition_file(tmp_path: Path) -> None:
    df = _make_df([
        {"ts": datetime(2026, 4, 13, 12, 0, tzinfo=UTC), "instrument": "A", "value": 1.0},
    ])
    n = write_partitioned(df, root=tmp_path, stream="options_chain", symbol="BTC",
                          key_cols=["ts", "instrument"])

    target = tmp_path / "options_chain" / "BTC" / "2026-04-13.parquet"
    assert target.exists()
    assert n == 1
    assert pl.read_parquet(target).height == 1


def test_second_write_appends_new_rows(tmp_path: Path) -> None:
    first = _make_df([
        {"ts": datetime(2026, 4, 13, 12, 0, tzinfo=UTC), "instrument": "A", "value": 1.0},
    ])
    second = _make_df([
        {"ts": datetime(2026, 4, 13, 12, 5, tzinfo=UTC), "instrument": "A", "value": 2.0},
    ])
    write_partitioned(first, root=tmp_path, stream="s", symbol="BTC", key_cols=["ts", "instrument"])
    write_partitioned(second, root=tmp_path, stream="s", symbol="BTC", key_cols=["ts", "instrument"])

    target = tmp_path / "s" / "BTC" / "2026-04-13.parquet"
    result = pl.read_parquet(target).sort("ts")
    assert result.height == 2
    assert result["value"].to_list() == [1.0, 2.0]


def test_duplicate_keys_are_deduped(tmp_path: Path) -> None:
    df = _make_df([
        {"ts": datetime(2026, 4, 13, 12, 0, tzinfo=UTC), "instrument": "A", "value": 1.0},
    ])
    write_partitioned(df, root=tmp_path, stream="s", symbol="BTC", key_cols=["ts", "instrument"])
    # Re-run same snapshot (idempotent restart) — must NOT duplicate
    write_partitioned(df, root=tmp_path, stream="s", symbol="BTC", key_cols=["ts", "instrument"])

    target = tmp_path / "s" / "BTC" / "2026-04-13.parquet"
    assert pl.read_parquet(target).height == 1


def test_different_days_go_to_different_files(tmp_path: Path) -> None:
    df = _make_df([
        {"ts": datetime(2026, 4, 13, 23, 55, tzinfo=UTC), "instrument": "A", "value": 1.0},
        {"ts": datetime(2026, 4, 14, 0, 0, tzinfo=UTC), "instrument": "A", "value": 2.0},
    ])
    write_partitioned(df, root=tmp_path, stream="s", symbol="BTC", key_cols=["ts", "instrument"])

    f1 = tmp_path / "s" / "BTC" / "2026-04-13.parquet"
    f2 = tmp_path / "s" / "BTC" / "2026-04-14.parquet"
    assert f1.exists() and f2.exists()
    assert pl.read_parquet(f1).height == 1
    assert pl.read_parquet(f2).height == 1


def test_no_tmp_file_remains_after_success(tmp_path: Path) -> None:
    df = _make_df([
        {"ts": datetime(2026, 4, 13, 12, 0, tzinfo=UTC), "instrument": "A", "value": 1.0},
    ])
    write_partitioned(df, root=tmp_path, stream="s", symbol="BTC", key_cols=["ts", "instrument"])
    day_dir = tmp_path / "s" / "BTC"
    leftovers = list(day_dir.glob("*.tmp"))
    assert leftovers == []


def test_empty_frame_is_noop(tmp_path: Path) -> None:
    empty = pl.DataFrame(
        schema={
            "ts": pl.Datetime("us", "UTC"),
            "instrument": pl.Utf8,
            "value": pl.Float64,
        }
    )
    n = write_partitioned(empty, root=tmp_path, stream="s", symbol="BTC",
                          key_cols=["ts", "instrument"])
    assert n == 0
    target_dir = tmp_path / "s" / "BTC"
    if target_dir.exists():
        assert list(target_dir.glob("*.parquet")) == []


def test_ts_column_required() -> None:
    df = pl.DataFrame([{"instrument": "A", "value": 1.0}])
    with pytest.raises(ValueError, match="ts"):
        write_partitioned(df, root=Path("/tmp/irrelevant"), stream="s", symbol="BTC",
                          key_cols=["instrument"])
