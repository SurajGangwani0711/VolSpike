"""Market-structure insights computed per snapshot from an options chain log."""

import numpy as np
import pandas as pd

from .analytics import add_flow_metrics


def enrich(df: pd.DataFrame, iv_threshold_pct: float) -> pd.DataFrame:
    """Flow metrics plus moneyness and days-to-expiry for every contract row."""
    df = add_flow_metrics(df, iv_threshold_pct)
    df["moneyness"] = df["details.strike_price"] / df["spot_price"] - 1
    df["dte"] = (df["details.expiration_date"] - df["timestamp"].dt.normalize()).dt.days
    return df


def _iv_near_strike(contracts: pd.DataFrame, strike: float, max_gap: float = 0.01) -> float:
    """IV of the contract closest to `strike`, or NaN if none is within `max_gap` (1%)."""
    c = contracts.dropna(subset=["implied_volatility"])
    c = c[c["implied_volatility"] > 0]
    if c.empty or np.isnan(strike):
        return np.nan
    gap = (c["details.strike_price"] - strike).abs()
    if gap.min() > strike * max_gap:
        return np.nan
    return float(c.loc[gap.idxmin(), "implied_volatility"])


def snapshot_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per timestamp: spot, ATM IV, skew, put/call flow, spikes.

    Uses the nearest expiry only so values are comparable across snapshots.
    Skew is the IV of a put 1% below spot minus a call 1% above it - a
    moneyness-based measure that still works on 0DTE chains, where deltas are
    too steep for a stable 25-delta reading.
    """
    front = df[df["details.expiration_date"] == df.groupby("timestamp")[
        "details.expiration_date"
    ].transform("min")]

    rows = []
    for ts, snap in front.groupby("timestamp"):
        calls = snap[snap["details.contract_type"] == "call"]
        puts = snap[snap["details.contract_type"] == "put"]
        call_vol, put_vol = calls["day.volume"].sum(), puts["day.volume"].sum()
        spot = snap["spot_price"].iloc[0]
        rows.append(
            {
                "timestamp": ts,
                "spot_price": spot,
                "atm_iv": pd.Series([_iv_near_strike(calls, spot), _iv_near_strike(puts, spot)]).mean(),
                "skew": _iv_near_strike(puts, spot * 0.99) - _iv_near_strike(calls, spot * 1.01),
                "call_volume": call_vol,
                "put_volume": put_vol,
                "put_call_ratio": put_vol / call_vol if call_vol else np.nan,
                "call_flow": calls["volume_change"].sum(),
                "put_flow": puts["volume_change"].sum(),
                "iv_spikes": int(snap["iv_spike"].sum()),
            }
        )
    return pd.DataFrame(rows)


def unusual_volume(df: pd.DataFrame, z: float = 3.0) -> pd.DataFrame:
    """Contracts whose minute volume change is a z-score outlier for that contract."""
    g = df.groupby("details.ticker")["volume_change"]
    std = g.transform("std").replace(0, np.nan)
    df = df.assign(volume_z=(df["volume_change"] - g.transform("mean")) / std)
    return df[df["volume_z"] > z].sort_values("volume_z", ascending=False)


def headline_stats(df: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Compact numbers for KPI tiles and for the AI analyst prompt."""
    valid = summary.dropna(subset=["spot_price"])
    valid = valid if not valid.empty else summary
    first, last = valid.iloc[0], valid.iloc[-1]
    spikes = df[df["iv_spike"]]
    top_strikes = (
        spikes.groupby(["details.contract_type", "details.strike_price"])
        .size()
        .sort_values(ascending=False)
        .head(5)
    )
    return {
        "snapshots": int(summary["timestamp"].nunique()),
        "window": f"{summary['timestamp'].min()} -> {summary['timestamp'].max()}",
        "contracts": int(df["details.ticker"].nunique()),
        "spot_start": round(float(first["spot_price"]), 2),
        "spot_end": round(float(last["spot_price"]), 2),
        "atm_iv_start": round(float(first["atm_iv"]), 4),
        "atm_iv_end": round(float(last["atm_iv"]), 4),
        "skew_mean": round(float(summary["skew"].mean()), 4),
        "put_call_ratio_end": round(float(summary["put_call_ratio"].iloc[-1]), 3),
        "total_iv_spikes": int(len(spikes)),
        "spike_rate_pct": round(100 * len(spikes) / max(len(df), 1), 2),
        "most_spiking_strikes": {f"{t} {k:g}": int(n) for (t, k), n in top_strikes.items()},
    }
