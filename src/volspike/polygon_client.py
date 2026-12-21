"""Thin client for the Polygon.io REST endpoints used by the monitor."""

from datetime import date, timedelta

import requests

BASE_URL = "https://api.polygon.io"


class PolygonError(RuntimeError):
    pass


class PolygonClient:
    def __init__(self, api_key: str, session: requests.Session | None = None):
        self.api_key = api_key
        self.session = session or requests.Session()

    def _get(self, url: str, params: dict | None = None, timeout: int = 15) -> dict:
        params = dict(params or {})
        params["apiKey"] = self.api_key
        try:
            resp = self.session.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            # Never leak the key through the exception message
            raise PolygonError(str(exc).replace(self.api_key, "***")) from None
        return resp.json()

    def get_spot_price(self, ticker: str) -> float | None:
        """Latest underlying price from the stock snapshot.

        Falls back from today's bar to the last trade and then the previous
        close, because `day.c` is 0 before the first trade of the session.
        """
        data = self._get(
            f"{BASE_URL}/v2/snapshot/locale/us/markets/stocks/tickers/{ticker}", timeout=10
        )
        snap = data.get("ticker") or {}
        for price in (
            (snap.get("day") or {}).get("c"),
            (snap.get("lastTrade") or {}).get("p"),
            (snap.get("prevDay") or {}).get("c"),
        ):
            if price:
                return float(price)
        return None

    def get_options_chain(self, ticker: str, max_dte: int | None = None) -> list[dict]:
        """Full options-chain snapshot, following `next_url` pagination.

        `max_dte` limits the chain to contracts expiring within that many days,
        which keeps the request count small for very liquid underlyings.
        """
        params: dict = {"limit": 250}
        if max_dte is not None:
            today = date.today()
            params["expiration_date.gte"] = today.isoformat()
            params["expiration_date.lte"] = (today + timedelta(days=max_dte)).isoformat()

        results: list[dict] = []
        url: str | None = f"{BASE_URL}/v3/snapshot/options/{ticker}"
        while url:
            page = self._get(url, params)
            results.extend(page.get("results", []))
            url = page.get("next_url")
            params = {}  # next_url already carries the cursor and filters
        return results
