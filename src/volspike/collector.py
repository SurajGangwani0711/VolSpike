"""Live collector: polls Polygon every minute and appends near-the-money snapshots."""

import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .analytics import CONTRACT_COL, IV_COL, select_strike_window
from .config import Settings
from .datasets import DATA_DIR, infer_spot
from .polygon_client import PolygonClient, PolygonError

NY = ZoneInfo("America/New_York")
SESSION_OPEN, SESSION_CLOSE = dtime(9, 30), dtime(16, 0)


def market_is_open(now: datetime | None = None) -> bool:
    now = (now or datetime.now(NY)).astimezone(NY)
    return now.weekday() < 5 and SESSION_OPEN <= now.time() <= SESSION_CLOSE


class Collector:
    def __init__(self, settings: Settings, out_dir: Path = DATA_DIR / "live"):
        self.s = settings
        self.client = PolygonClient(settings.polygon_api_key)
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.last_iv: dict[str, float] = {}

    def out_file(self, now: datetime) -> Path:
        return self.out_dir / f"{self.s.ticker.lower()}_{now:%Y-%m-%d}.csv"

    def snapshot(self) -> pd.DataFrame | None:
        now = datetime.now(NY).replace(microsecond=0, tzinfo=None)
        chain = pd.json_normalize(self.client.get_options_chain(self.s.ticker, self.s.max_dte))
        spot = self.spot_price(chain, now)
        if spot is None or chain.empty:
            print(f"[{now}] Missing data (spot={spot}, contracts={len(chain)})")
            return None

        df = select_strike_window(chain, spot, self.s.strikes_each_side)
        df.insert(0, "timestamp", now)
        df.insert(1, "spot_price", spot)

        path = self.out_file(now)
        # Append-only CSV: cheap per write and never rewrites earlier history.
        # Align to the existing header since Polygon omits fields (e.g. greeks) at times.
        if path.exists():
            df = df.reindex(columns=pd.read_csv(path, nrows=0).columns)
        df.to_csv(path, mode="a", header=not path.exists(), index=False)
        self.report_spikes(df, now, spot)
        return df

    def spot_price(self, chain: pd.DataFrame, now: datetime) -> float | None:
        """Stock snapshot first; options-only plans fall back to the chain itself."""
        try:
            if spot := self.client.get_spot_price(self.s.ticker):
                return spot
        except PolygonError as exc:
            print(f"Stock snapshot unavailable ({exc}); using the options chain instead")
        if "underlying_asset.price" in chain and chain["underlying_asset.price"].notna().any():
            return float(chain["underlying_asset.price"].dropna().iloc[0])
        if {"greeks.delta", "details.expiration_date"} <= set(chain.columns):
            probe = chain.assign(timestamp=now)
            probe["details.expiration_date"] = pd.to_datetime(probe["details.expiration_date"])
            spot = infer_spot(probe).iloc[0]
            return None if pd.isna(spot) else float(spot)
        return None

    def report_spikes(self, df: pd.DataFrame, now: datetime, spot: float) -> None:
        spikes = []
        for contract, iv in zip(df[CONTRACT_COL], df[IV_COL]):
            prev = self.last_iv.get(contract)
            if prev and iv == iv:  # skip NaN
                change = (iv - prev) / prev * 100
                if abs(change) > self.s.iv_threshold_pct:
                    spikes.append(f"{contract} {prev:.3f}->{iv:.3f} ({change:+.1f}%)")
            if iv == iv:
                self.last_iv[contract] = iv
        print(f"[{now}] {self.s.ticker} ${spot:.2f} | {len(df)} contracts | {len(spikes)} IV spikes")
        for line in spikes:
            print(f"   ! {line}")

    def run(self, always: bool = False) -> None:
        print(
            f"Collecting {self.s.ticker}: ATM +/-{self.s.strikes_each_side} strikes, "
            f"expiries <= {self.s.max_dte}d, every {self.s.poll_seconds}s -> {self.out_dir}"
        )
        while True:
            if always or market_is_open():
                try:
                    self.snapshot()
                except PolygonError as exc:
                    print(f"Polygon error: {exc}")
            else:
                print(f"[{datetime.now(NY):%H:%M} ET] Market closed - waiting")
            time.sleep(self.s.poll_seconds)
