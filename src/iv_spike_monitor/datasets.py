"""Loading snapshot logs (Excel or CSV) into one normalized schema."""

from pathlib import Path

import numpy as np
import pandas as pd

from .analytics import normalize_columns

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SUFFIXES = {".xlsx", ".csv"}
# Polygon reports placeholder IVs (e.g. 20.0 = 2000%, or ~0) once a contract can
# no longer be priced; anything outside this range is treated as missing.
MIN_VALID_IV, MAX_VALID_IV = 0.01, 10.0


def list_datasets(data_dir: Path = DATA_DIR) -> list[Path]:
    """All snapshot logs under data/raw and data/live, newest first."""
    files = [
        p for sub in ("raw", "live") for p in (data_dir / sub).glob("*") if p.suffix in SUFFIXES
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def read_snapshots(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
    df = normalize_columns(df)
    if "spot_price" not in df.columns:
        df["spot_price"] = np.nan
    df["details.expiration_date"] = pd.to_datetime(df["details.expiration_date"])
    iv = df["implied_volatility"]
    df["implied_volatility"] = iv.where(iv.between(MIN_VALID_IV, MAX_VALID_IV))
    df["spot_price"] = df["spot_price"].fillna(infer_spot(df))
    return df


def infer_spot(df: pd.DataFrame) -> pd.Series:
    """Estimate the underlying price per snapshot where it was not recorded.

    For each timestamp, interpolate the strike at which call delta crosses
    0.5 on the nearest expiry - a close proxy for the at-the-money price.
    """
    calls = df[(df["details.contract_type"] == "call") & df["greeks.delta"].notna()]
    calls = calls[calls["details.expiration_date"] == calls.groupby("timestamp")[
        "details.expiration_date"
    ].transform("min")]

    def crossing(snap: pd.DataFrame) -> float:
        snap = snap.sort_values("details.strike_price")
        k, d = snap["details.strike_price"].to_numpy(), snap["greeks.delta"].to_numpy()
        # Adjacent strikes whose (non-degenerate) deltas straddle 0.5
        for i in range(len(k) - 1):
            if 0.5 <= d[i] < 0.98 and 0.02 < d[i + 1] < 0.5:
                return float(k[i] + (d[i] - 0.5) / (d[i] - d[i + 1]) * (k[i + 1] - k[i]))
        return np.nan

    spot = calls.groupby("timestamp").apply(crossing, include_groups=False)
    return df["timestamp"].map(spot)


def underlying(df: pd.DataFrame) -> str:
    if "underlying_asset.ticker" in df.columns and df["underlying_asset.ticker"].notna().any():
        return str(df["underlying_asset.ticker"].dropna().iloc[0])
    return str(df["details.ticker"].iloc[0]).split(":")[-1][:3]
