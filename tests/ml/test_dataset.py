from datetime import UTC, datetime, timedelta

import pytest

from gamma_exposure.ml.dataset import load_panel


def test_load_panel_joins_streams(tmp_data_root):
    panel = load_panel(
        root=tmp_data_root,
        symbol="BTC",
        start=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
        end=datetime(2026, 4, 2, 23, 59, tzinfo=UTC),
    )
    expected_cols = {
        "ts", "symbol",
        "spot_index", "total_gex", "zero_gamma_level", "max_pain",
        "call_wall", "put_wall", "pcr_oi", "total_call_oi", "total_put_oi", "n_instruments",
        "open", "high", "low", "close", "volume",
        "current_funding", "funding_8h", "open_interest", "mark_price", "index_price",
    }
    assert expected_cols.issubset(set(panel.columns))
    assert panel.height == 500
    assert panel["ts"].is_sorted()


def test_load_panel_preserves_gaps(tmp_data_root):
    panel = load_panel(
        root=tmp_data_root,
        symbol="BTC",
        start=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
        end=datetime(2026, 4, 2, 23, 59, tzinfo=UTC),
    )
    diffs = panel["ts"].diff().drop_nulls()
    unique = set(diffs.to_list())
    assert len(unique) == 1
    assert diffs.to_list()[0] == timedelta(minutes=5)


def test_load_panel_fails_on_missing_symbol(tmp_data_root):
    with pytest.raises(FileNotFoundError):
        load_panel(
            root=tmp_data_root,
            symbol="DOGE",
            start=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
            end=datetime(2026, 4, 2, 23, 59, tzinfo=UTC),
        )
