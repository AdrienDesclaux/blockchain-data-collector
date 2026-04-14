"""Collector for the full BTC/ETH options chain on Deribit.

Strategy:
- One call to `get_book_summary_by_currency` returns every active option with
  mark price, mark IV, open interest, underlying index, and volume.
- The response does NOT include greeks. Fetching greeks per-instrument would
  require ~1500 extra HTTP calls per snapshot. Instead, we compute Black-Scholes
  gamma locally from IV + strike + spot + time-to-expiry. This matches the
  standard approach used by public GEX dashboards (SpotGamma, Amberdata).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import polars as pl

from gamma_exposure.deribit_client import DeribitClient

_EXPIRY_HOUR_UTC = 8  # Deribit options expire at 08:00 UTC


@dataclass(frozen=True)
class ParsedInstrument:
    symbol: str
    expiry: datetime
    strike: float
    option_type: str  # "call" | "put"


_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def parse_instrument_name(name: str) -> ParsedInstrument:
    """Parse 'BTC-26JUN26-70000-C' style instrument names."""
    parts = name.split("-")
    if len(parts) != 4:
        raise ValueError(f"not an option instrument: {name}")
    symbol, expiry_part, strike_part, type_part = parts
    try:
        # Expiry format is DDMONYY or DMONYY — split on the first alphabetic run
        i = 0
        while i < len(expiry_part) and expiry_part[i].isdigit():
            i += 1
        day = int(expiry_part[:i])
        j = i
        while j < len(expiry_part) and expiry_part[j].isalpha():
            j += 1
        month = _MONTH_MAP[expiry_part[i:j].upper()]
        year = 2000 + int(expiry_part[j:])
        expiry = datetime(year, month, day, _EXPIRY_HOUR_UTC, 0, tzinfo=UTC)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"cannot parse expiry from {name}") from exc

    try:
        strike = float(strike_part)
    except ValueError as exc:
        raise ValueError(f"cannot parse strike from {name}") from exc

    if type_part == "C":
        option_type = "call"
    elif type_part == "P":
        option_type = "put"
    else:
        raise ValueError(f"unknown option type in {name}")

    return ParsedInstrument(symbol=symbol, expiry=expiry, strike=strike, option_type=option_type)


def bs_gamma(*, spot: float, strike: float, tte_years: float, sigma: float) -> float:
    """Black-Scholes gamma (r=0, q=0). Same for calls and puts.

    gamma = phi(d1) / (S * sigma * sqrt(T))
    where d1 = (ln(S/K) + sigma^2 * T / 2) / (sigma * sqrt(T))
    """
    if tte_years <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        return 0.0
    sqrt_t = math.sqrt(tte_years)
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tte_years) / (sigma * sqrt_t)
    phi_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    return phi_d1 / (spot * sigma * sqrt_t)


async def fetch_options_chain(
    client: DeribitClient,
    symbol: str,
    *,
    now: datetime,
) -> pl.DataFrame:
    """Fetch and normalize the full options chain for `symbol` (BTC / ETH).

    Returns a DataFrame with columns:
        ts, symbol, instrument_name, strike, expiry_ts, option_type,
        open_interest, mark_price, mark_iv, volume, underlying_index,
        tte_years, gamma
    """
    raw = await client.get(
        "get_book_summary_by_currency",
        {"currency": symbol, "kind": "option"},
    )
    return build_options_frame(raw, symbol=symbol, ts=now)


def build_options_frame(
    raw: list[dict[str, Any]],
    *,
    symbol: str,
    ts: datetime,
) -> pl.DataFrame:
    """Pure function — takes Deribit's book_summary response and returns a frame."""
    rows: list[dict[str, Any]] = []
    for item in raw:
        name = item.get("instrument_name", "")
        try:
            parsed = parse_instrument_name(name)
        except ValueError:
            continue
        if parsed.symbol != symbol:
            continue

        underlying = item.get("underlying_price") or item.get("estimated_delivery_price")
        if underlying is None:
            continue

        mark_iv = item.get("mark_iv")
        if mark_iv is None:
            continue
        sigma = float(mark_iv) / 100.0  # Deribit returns IV in percent

        tte_years = max((parsed.expiry - ts).total_seconds() / (365.25 * 24 * 3600), 0.0)
        gamma = bs_gamma(
            spot=float(underlying),
            strike=parsed.strike,
            tte_years=tte_years,
            sigma=sigma,
        )

        rows.append(
            {
                "ts": ts,
                "symbol": symbol,
                "instrument_name": name,
                "strike": parsed.strike,
                "expiry_ts": parsed.expiry,
                "option_type": parsed.option_type,
                "open_interest": float(item.get("open_interest") or 0.0),
                "mark_price": float(item.get("mark_price") or 0.0),
                "mark_iv": sigma,
                "volume": float(item.get("volume") or 0.0),
                "underlying_index": float(underlying),
                "tte_years": tte_years,
                "gamma": gamma,
            }
        )

    if not rows:
        return pl.DataFrame(
            schema={
                "ts": pl.Datetime("us", "UTC"),
                "symbol": pl.Utf8,
                "instrument_name": pl.Utf8,
                "strike": pl.Float64,
                "expiry_ts": pl.Datetime("us", "UTC"),
                "option_type": pl.Utf8,
                "open_interest": pl.Float64,
                "mark_price": pl.Float64,
                "mark_iv": pl.Float64,
                "volume": pl.Float64,
                "underlying_index": pl.Float64,
                "tte_years": pl.Float64,
                "gamma": pl.Float64,
            }
        )

    return pl.DataFrame(rows).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC")),
        pl.col("expiry_ts").cast(pl.Datetime("us", "UTC")),
    )
