"""Gamma exposure and related option-chain features.

Assumptions:
- Dealer positioning: dealers are net SHORT calls and net LONG puts. This is the
  standard SpotGamma convention, so call gamma contributes +, put gamma contributes -.
- Crypto contract size is 1 unit of underlying (Deribit). Gamma values returned by
  Deribit are per-underlying.
- GEX units are gamma-dollars (sum of sign * OI * gamma * spot^2). Absolute scale is
  arbitrary but consistent across snapshots.
"""

from __future__ import annotations

from typing import Any

import polars as pl


def _signed_gamma_by_strike(chain: pl.DataFrame, spot: float) -> pl.DataFrame:
    """Return per-strike signed gamma exposure (call + put combined)."""
    sign = pl.when(pl.col("option_type") == "call").then(1.0).otherwise(-1.0)
    return (
        chain.with_columns(
            (sign * pl.col("open_interest") * pl.col("gamma") * (spot**2)).alias("gex")
        )
        .group_by("strike")
        .agg(pl.col("gex").sum())
        .sort("strike")
    )


def total_gex(chain: pl.DataFrame, spot: float) -> float | None:
    if chain.is_empty():
        return None
    gex_df = _signed_gamma_by_strike(chain, spot)
    return float(gex_df["gex"].sum())


def zero_gamma_level(chain: pl.DataFrame, spot: float) -> float | None:
    """Lowest strike where cumulative signed GEX (walking low->high) becomes >= 0.

    If GEX is already non-negative at the lowest strike, returns that strike.
    If it never crosses, returns the highest strike.
    """
    if chain.is_empty():
        return None
    gex_df = _signed_gamma_by_strike(chain, spot).with_columns(
        pl.col("gex").cum_sum().alias("cum_gex")
    )
    crossings = gex_df.filter(pl.col("cum_gex") >= 0)
    if crossings.is_empty():
        return float(gex_df["strike"].max())
    return float(crossings["strike"].item(0))


def max_pain(chain: pl.DataFrame) -> float | None:
    """Strike that minimises total option-writer payout at expiry.

    For each candidate strike S*, total payout = sum over all options of intrinsic
    value at S*. Candidate set = all strikes present in the chain.
    """
    if chain.is_empty():
        return None
    strikes = chain["strike"].unique().sort().to_list()

    best_strike = strikes[0]
    best_pain = float("inf")
    calls = chain.filter(pl.col("option_type") == "call")
    puts = chain.filter(pl.col("option_type") == "put")

    for s_star in strikes:
        call_pain = (
            (
                (pl.lit(s_star) - pl.col("strike")).clip(lower_bound=0.0)
                * pl.col("open_interest")
            )
            .sum()
        )
        put_pain = (
            (
                (pl.col("strike") - pl.lit(s_star)).clip(lower_bound=0.0)
                * pl.col("open_interest")
            )
            .sum()
        )
        total = (
            calls.select(call_pain).item() if not calls.is_empty() else 0.0
        ) + (
            puts.select(put_pain).item() if not puts.is_empty() else 0.0
        )
        if total < best_pain:
            best_pain = float(total)
            best_strike = s_star
    return float(best_strike)


def _wall(chain: pl.DataFrame, spot: float, option_type: str, band_pct: float) -> float | None:
    if chain.is_empty():
        return None
    low, high = spot * (1 - band_pct), spot * (1 + band_pct)
    band = chain.filter(
        (pl.col("option_type") == option_type)
        & (pl.col("strike") >= low)
        & (pl.col("strike") <= high)
    )
    if band.is_empty():
        return None
    grouped = band.group_by("strike").agg(pl.col("open_interest").sum()).sort(
        "open_interest", descending=True
    )
    return float(grouped["strike"].item(0))


def call_wall(chain: pl.DataFrame, spot: float, band_pct: float = 0.2) -> float | None:
    return _wall(chain, spot, "call", band_pct)


def put_wall(chain: pl.DataFrame, spot: float, band_pct: float = 0.2) -> float | None:
    return _wall(chain, spot, "put", band_pct)


def pcr_oi(chain: pl.DataFrame) -> float | None:
    if chain.is_empty():
        return None
    call_oi = chain.filter(pl.col("option_type") == "call")["open_interest"].sum()
    put_oi = chain.filter(pl.col("option_type") == "put")["open_interest"].sum()
    if call_oi == 0:
        return None
    return float(put_oi) / float(call_oi)


def compute_features(chain: pl.DataFrame, spot: float) -> dict[str, Any]:
    """Aggregate all scalar features from an options chain snapshot."""
    n = int(chain.height)
    if n == 0:
        return {
            "total_gex": None,
            "zero_gamma_level": None,
            "max_pain": None,
            "call_wall": None,
            "put_wall": None,
            "pcr_oi": None,
            "total_call_oi": 0.0,
            "total_put_oi": 0.0,
            "n_instruments": 0,
        }

    total_call_oi = float(
        chain.filter(pl.col("option_type") == "call")["open_interest"].sum()
    )
    total_put_oi = float(
        chain.filter(pl.col("option_type") == "put")["open_interest"].sum()
    )

    return {
        "total_gex": total_gex(chain, spot),
        "zero_gamma_level": zero_gamma_level(chain, spot),
        "max_pain": max_pain(chain),
        "call_wall": call_wall(chain, spot),
        "put_wall": put_wall(chain, spot),
        "pcr_oi": pcr_oi(chain),
        "total_call_oi": total_call_oi,
        "total_put_oi": total_put_oi,
        "n_instruments": n,
    }
