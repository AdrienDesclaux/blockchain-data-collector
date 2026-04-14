"""Unit tests for features.gex — hand-computed expected values.

Fixture chain (spot = 100):
    strike  call_oi  put_oi  gamma
    90      5        15      0.01
    100     20       20      0.02
    110     25       5       0.01

Hand-computed:
    GEX per strike at spot=100:
      K=90:  +5*0.01*100^2 - 15*0.01*100^2 = 500 - 1500 = -1000
      K=100: +20*0.02*100^2 - 20*0.02*100^2 = 0
      K=110: +25*0.01*100^2 -  5*0.01*100^2 = 2500 - 500 = +2000
    Total GEX = +1000

    Cumulative (walking strikes low -> high):
      after K=90: -1000
      after K=100: -1000
      after K=110: +1000   <- first non-negative => zero-gamma level = 110

    Max pain:
      S*=90:  puts (100-90)*20 + (110-90)*5 = 200 + 100 = 300; calls = 0; total 300
      S*=100: calls (100-90)*5 = 50; puts (110-100)*5 = 50; total 100  <- min
      S*=110: calls (110-90)*5 + (110-100)*20 = 100 + 200 = 300; puts = 0; total 300

    PCR OI = (15+20+5) / (5+20+25) = 40/50 = 0.8
    Call wall (largest call_oi within ±20% of spot) = 110 (25 contracts)
    Put  wall (largest put_oi  within ±20% of spot) = 100 (20 contracts)
"""

from __future__ import annotations

import polars as pl
import pytest

from gamma_exposure.features.gex import (
    call_wall,
    compute_features,
    max_pain,
    pcr_oi,
    put_wall,
    total_gex,
    zero_gamma_level,
)


@pytest.fixture
def toy_chain() -> pl.DataFrame:
    rows = [
        # K=90
        {"instrument_name": "T-90-C", "strike": 90.0, "option_type": "call",
         "open_interest": 5.0, "gamma": 0.01},
        {"instrument_name": "T-90-P", "strike": 90.0, "option_type": "put",
         "open_interest": 15.0, "gamma": 0.01},
        # K=100
        {"instrument_name": "T-100-C", "strike": 100.0, "option_type": "call",
         "open_interest": 20.0, "gamma": 0.02},
        {"instrument_name": "T-100-P", "strike": 100.0, "option_type": "put",
         "open_interest": 20.0, "gamma": 0.02},
        # K=110
        {"instrument_name": "T-110-C", "strike": 110.0, "option_type": "call",
         "open_interest": 25.0, "gamma": 0.01},
        {"instrument_name": "T-110-P", "strike": 110.0, "option_type": "put",
         "open_interest": 5.0, "gamma": 0.01},
    ]
    return pl.DataFrame(rows)


SPOT = 100.0


def test_total_gex(toy_chain: pl.DataFrame) -> None:
    assert total_gex(toy_chain, spot=SPOT) == pytest.approx(1000.0)


def test_zero_gamma_level(toy_chain: pl.DataFrame) -> None:
    assert zero_gamma_level(toy_chain, spot=SPOT) == pytest.approx(110.0)


def test_max_pain(toy_chain: pl.DataFrame) -> None:
    assert max_pain(toy_chain) == pytest.approx(100.0)


def test_pcr_oi(toy_chain: pl.DataFrame) -> None:
    assert pcr_oi(toy_chain) == pytest.approx(0.8)


def test_call_wall(toy_chain: pl.DataFrame) -> None:
    assert call_wall(toy_chain, spot=SPOT) == pytest.approx(110.0)


def test_put_wall(toy_chain: pl.DataFrame) -> None:
    assert put_wall(toy_chain, spot=SPOT) == pytest.approx(100.0)


def test_compute_features_returns_all_keys(toy_chain: pl.DataFrame) -> None:
    feats = compute_features(toy_chain, spot=SPOT)
    required = {
        "total_gex", "zero_gamma_level", "max_pain",
        "call_wall", "put_wall", "pcr_oi",
        "total_call_oi", "total_put_oi", "n_instruments",
    }
    assert required <= set(feats.keys())
    assert feats["total_gex"] == pytest.approx(1000.0)
    assert feats["n_instruments"] == 6


def test_empty_chain_returns_none_features() -> None:
    empty = pl.DataFrame(schema={
        "instrument_name": pl.Utf8, "strike": pl.Float64,
        "option_type": pl.Utf8, "open_interest": pl.Float64,
        "gamma": pl.Float64,
    })
    feats = compute_features(empty, spot=SPOT)
    assert feats["n_instruments"] == 0
    assert feats["total_gex"] is None
    assert feats["zero_gamma_level"] is None


def test_total_gex_scales_with_spot_squared(toy_chain: pl.DataFrame) -> None:
    # Doubling spot should quadruple GEX (spot^2 term)
    assert total_gex(toy_chain, spot=200.0) == pytest.approx(4000.0)
