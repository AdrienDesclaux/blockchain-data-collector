"""Tests for instrument-name parsing and Black-Scholes gamma computation."""

from __future__ import annotations

from datetime import UTC, datetime
from math import isclose

import pytest

from gamma_exposure.collectors.options_chain import (
    bs_gamma,
    parse_instrument_name,
)


class TestParseInstrumentName:
    def test_btc_call(self) -> None:
        parsed = parse_instrument_name("BTC-26JUN26-70000-C")
        assert parsed.symbol == "BTC"
        assert parsed.strike == 70000.0
        assert parsed.option_type == "call"
        assert parsed.expiry == datetime(2026, 6, 26, 8, 0, tzinfo=UTC)

    def test_eth_put(self) -> None:
        parsed = parse_instrument_name("ETH-1AUG25-3500-P")
        assert parsed.symbol == "ETH"
        assert parsed.strike == 3500.0
        assert parsed.option_type == "put"
        assert parsed.expiry == datetime(2025, 8, 1, 8, 0, tzinfo=UTC)

    def test_fractional_strike_not_allowed(self) -> None:
        # Deribit uses integer strikes for BTC/ETH options — reject others defensively
        with pytest.raises(ValueError):
            parse_instrument_name("BTC-SOMETHING-NOT-AN-OPTION")


class TestBlackScholesGamma:
    def test_atm_gamma_is_positive(self) -> None:
        g = bs_gamma(spot=100.0, strike=100.0, tte_years=0.25, sigma=0.6)
        assert g > 0

    def test_atm_gamma_higher_than_deep_otm(self) -> None:
        atm = bs_gamma(spot=100.0, strike=100.0, tte_years=0.25, sigma=0.6)
        otm = bs_gamma(spot=100.0, strike=200.0, tte_years=0.25, sigma=0.6)
        assert atm > otm

    def test_known_value(self) -> None:
        # Known BS gamma for S=100, K=100, T=1, sigma=0.2, r=0
        # d1 = (0 + 0.02)/0.2 = 0.1
        # gamma = phi(0.1) / (100 * 0.2 * 1) = 0.39695... / 20 ~= 0.01985
        g = bs_gamma(spot=100.0, strike=100.0, tte_years=1.0, sigma=0.2)
        assert isclose(g, 0.01985, abs_tol=1e-4)

    def test_zero_sigma_or_zero_tte_returns_zero(self) -> None:
        assert bs_gamma(spot=100.0, strike=100.0, tte_years=0.0, sigma=0.6) == 0.0
        assert bs_gamma(spot=100.0, strike=100.0, tte_years=0.25, sigma=0.0) == 0.0
