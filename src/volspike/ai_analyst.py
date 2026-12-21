"""AI analyst: turns computed insights into a plain-English market brief with Claude."""

import json
import os

import anthropic

MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You are an options-flow analyst writing a short desk note for a trader.
You receive pre-computed statistics from an intraday options-chain log: underlying
price path, at-the-money implied volatility, put-vs-call IV skew, put/call volume,
minute-level IV spikes, machine-learning anomaly flags and the validation scores of
a model that forecasts IV spikes.

Write in Markdown with these sections: **Summary** (2-3 sentences), **Volatility**,
**Flow & positioning**, **Anomalies worth checking**, **Model read-out**, **Caveats**.
Ground every claim in the numbers provided and quote them. If a number is missing or
null, say the data does not support that reading rather than guessing. Note that IV
on same-day (0DTE) options is naturally jumpy near expiry. Do not give buy/sell
recommendations; this is descriptive analysis, not financial advice."""


def is_configured() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def generate_brief(context: dict, effort: str = "medium") -> str:
    """Ask Claude for a market brief grounded in `context` (JSON-serializable)."""
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": effort},
        # Re-route automatically if a safety classifier declines the request
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[
            {
                "role": "user",
                "content": "Session statistics:\n```json\n"
                + json.dumps(context, indent=2, default=str)
                + "\n```\nWrite the desk note.",
            }
        ],
    )
    if response.stop_reason == "refusal":
        return "_The model declined to produce a brief for this data._"
    text = "".join(b.text for b in response.content if b.type == "text")
    if response.stop_reason == "max_tokens":
        text += "\n\n_(brief truncated)_"
    return text
