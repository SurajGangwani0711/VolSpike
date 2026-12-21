"""Pure DataFrame transforms: strike selection, volume flow and IV-spike detection."""

import pandas as pd

CONTRACT_COL = "details.ticker"
STRIKE_COL = "details.strike_price"
IV_COL = "implied_volatility"
VOLUME_COL = "day.volume"

# Older log files used different names for the same fields
LEGACY_COLUMNS = {
    "log_timestamp": "timestamp",
    "fmp_spot_price": "spot_price",
    "stock_price_c": "spot_price",
    "delta": "volume_change",
    "iv_alert_19pct": "iv_spike",
    "is_spike_19pct": "iv_spike",
    "iv_change_pct": "iv_pct_change",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename legacy columns so every log file shares one schema."""
    df = df.rename(columns={k: v for k, v in LEGACY_COLUMNS.items() if k in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def select_strike_window(chain: pd.DataFrame, spot: float, each_side: int) -> pd.DataFrame:
    """Keep the at-the-money strike plus `each_side` strikes above and below it."""
    strikes = sorted(chain[STRIKE_COL].dropna().unique())
    if not strikes:
        return chain.iloc[0:0]
    atm = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    window = strikes[max(0, atm - each_side) : atm + each_side + 1]
    return chain[chain[STRIKE_COL].isin(window)].copy()


def add_flow_metrics(df: pd.DataFrame, iv_threshold_pct: float) -> pd.DataFrame:
    """Add minute-over-minute volume change and IV % change per contract.

    Comparisons are made within a single trading day so the first snapshot of
    a new session is not compared against the previous day's close.
    """
    df = df.sort_values([CONTRACT_COL, "timestamp"]).reset_index(drop=True)
    groups = df.groupby([df[CONTRACT_COL], df["timestamp"].dt.date])

    if VOLUME_COL in df.columns:
        df["volume_change"] = groups[VOLUME_COL].diff().fillna(0)
    prev_iv = groups[IV_COL].shift()
    df["iv_pct_change"] = (df[IV_COL] - prev_iv) / prev_iv * 100
    df["iv_spike"] = df["iv_pct_change"].abs() > iv_threshold_pct
    return df


def spike_report(df: pd.DataFrame, iv_threshold_pct: float) -> pd.DataFrame:
    """Rows where a contract's IV moved more than the threshold between snapshots."""
    df = add_flow_metrics(normalize_columns(df), iv_threshold_pct)
    cols = [
        c
        for c in [
            "timestamp",
            "spot_price",
            "details.contract_type",
            "details.expiration_date",
            STRIKE_COL,
            CONTRACT_COL,
            IV_COL,
            "iv_pct_change",
            VOLUME_COL,
            "volume_change",
        ]
        if c in df.columns
    ]
    return df.loc[df["iv_spike"], cols].sort_values("timestamp").reset_index(drop=True)
