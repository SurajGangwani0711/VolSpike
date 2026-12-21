import pandas as pd
import pytest


@pytest.fixture
def chain_log() -> pd.DataFrame:
    """Two contracts over three snapshots on one day, plus one snapshot the next day."""
    ts = pd.to_datetime(
        ["2026-01-05 10:00", "2026-01-05 10:01", "2026-01-05 10:02", "2026-01-06 10:00"]
    )
    rows = []
    for t, call_iv, put_iv, vol in zip(ts, [0.20, 0.25, 0.25, 0.30], [0.30, 0.30, 0.20, 0.31], [100, 150, 175, 10]):
        rows.append({"timestamp": t, "details.ticker": "O:XC", "details.contract_type": "call",
                     "details.strike_price": 100, "implied_volatility": call_iv, "day.volume": vol})
        rows.append({"timestamp": t, "details.ticker": "O:XP", "details.contract_type": "put",
                     "details.strike_price": 100, "implied_volatility": put_iv, "day.volume": vol})
    return pd.DataFrame(rows)
