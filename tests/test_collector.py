import pandas as pd

from iv_spike_monitor.collector import Collector
from iv_spike_monitor.config import Settings
from iv_spike_monitor.polygon_client import PolygonError


def contract(strike: float, kind: str, delta: float, iv: float, volume: int) -> dict:
    return {
        "details": {"ticker": f"O:T{kind[0].upper()}{strike}", "strike_price": strike,
                    "contract_type": kind, "expiration_date": "2026-01-05"},
        "greeks": {"delta": delta},
        "implied_volatility": iv,
        "day": {"volume": volume},
    }


class FakeClient:
    """Stands in for Polygon: options-only plan, so the stock snapshot is forbidden."""

    def __init__(self):
        self.iv = 0.20

    def get_spot_price(self, ticker):
        raise PolygonError("403 Forbidden")

    def get_options_chain(self, ticker, max_dte=None):
        deltas = {97: 0.95, 98: 0.9, 99: 0.8, 100: 0.6, 101: 0.3, 102: 0.1, 103: 0.05}
        return [contract(k, "call", d, self.iv, 10) for k, d in deltas.items()]


def test_snapshot_appends_window_and_flags_spikes(tmp_path, capsys):
    collector = Collector(Settings(polygon_api_key="x", ticker="TST", strikes_each_side=1), tmp_path)
    collector.client = FakeClient()

    first = collector.snapshot()
    # Spot inferred from the 0.5-delta crossing (100.33), window = ATM +/- 1 strike
    assert sorted(first["details.strike_price"]) == [99, 100, 101]
    assert abs(first["spot_price"].iloc[0] - (100 + 0.1 / 0.3)) < 1e-9

    collector.client.iv = 0.30  # +50% IV on every contract
    collector.snapshot()
    out = capsys.readouterr().out
    assert "3 IV spikes" in out

    files = list(tmp_path.glob("tst_*.csv"))
    assert len(files) == 1
    assert len(pd.read_csv(files[0])) == 6  # two snapshots appended, history kept
