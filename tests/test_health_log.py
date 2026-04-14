"""Tests for health.append_run_log."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from gamma_exposure.health import RunRecord, append_run_log


def test_first_write_creates_file(tmp_path: Path) -> None:
    rec = RunRecord(
        ts=datetime(2026, 4, 13, 12, 0, tzinfo=UTC),
        collector="options_chain",
        symbol="BTC",
        status="ok",
        rows_written=1200,
        latency_ms=842.0,
        error=None,
    )
    append_run_log(rec, root=tmp_path)

    target = tmp_path / "collector_runs.parquet"
    assert target.exists()
    df = pl.read_parquet(target)
    assert df.height == 1
    assert df["status"].item(0) == "ok"
    assert df["rows_written"].item(0) == 1200


def test_second_write_appends(tmp_path: Path) -> None:
    base = datetime(2026, 4, 13, 12, 0, tzinfo=UTC)
    for i in range(3):
        append_run_log(
            RunRecord(
                ts=base,
                collector="options_chain",
                symbol="BTC",
                status="ok",
                rows_written=i,
                latency_ms=100.0,
                error=None,
            ),
            root=tmp_path,
        )
    df = pl.read_parquet(tmp_path / "collector_runs.parquet")
    assert df.height == 3
    assert df["rows_written"].to_list() == [0, 1, 2]


def test_failure_record_preserves_error(tmp_path: Path) -> None:
    append_run_log(
        RunRecord(
            ts=datetime(2026, 4, 13, 12, 0, tzinfo=UTC),
            collector="ohlcv",
            symbol="ETH",
            status="fail",
            rows_written=0,
            latency_ms=51.0,
            error="timeout after 15s",
        ),
        root=tmp_path,
    )
    df = pl.read_parquet(tmp_path / "collector_runs.parquet")
    assert df["status"].item(0) == "fail"
    assert df["error"].item(0) == "timeout after 15s"
