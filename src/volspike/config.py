"""Runtime configuration loaded from environment variables (or a local .env file)."""

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


@dataclass(frozen=True)
class Settings:
    polygon_api_key: str
    ticker: str = "IWM"
    poll_seconds: int = 60
    iv_threshold_pct: float = 19.0
    strikes_each_side: int = 4
    max_dte: int = 7


def load_settings() -> Settings:
    api_key = os.getenv("POLYGON_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "POLYGON_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return Settings(
        polygon_api_key=api_key,
        ticker=os.getenv("TICKER", "IWM").upper(),
        poll_seconds=int(os.getenv("POLL_SECONDS", "60")),
        iv_threshold_pct=float(os.getenv("IV_THRESHOLD_PCT", "19")),
        strikes_each_side=int(os.getenv("STRIKES_EACH_SIDE", "4")),
        max_dte=int(os.getenv("MAX_DTE", "7")),
    )
