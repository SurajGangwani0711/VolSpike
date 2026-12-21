# IV Spike Monitor

[![tests](https://github.com/SurajGangwani0711/iv-spike-monitor/actions/workflows/tests.yml/badge.svg)](https://github.com/SurajGangwani0711/iv-spike-monitor/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Real-time options volatility intelligence for ETFs and stocks.** IV Spike Monitor streams near-the-money options chains from Polygon.io every minute, detects sudden implied-volatility (IV) spikes and unusual volume, forecasts which contracts are likely to spike next with machine learning, and has Claude write a plain-English desk note on what happened. Everything comes together in an interactive Streamlit dashboard.

It was built to watch **IWM** (Russell 2000 ETF) 0DTE options and works for any optionable ticker (QQQ, AAPL, SPY, ...).

---

## Why

A sudden jump in implied volatility on a handful of strikes is often the first visible footprint of hedging demand, an incoming news reaction or a large position being built. Those moves happen minute-by-minute and disappear in end-of-day data. This project:

1. **Captures** the chain around the money at one-minute resolution.
2. **Measures** IV % change, new volume, ATM IV, put/call skew and put/call flow per snapshot.
3. **Flags** contracts whose IV moves more than a threshold (default **19 %**) between snapshots.
4. **Learns** which conditions precede a spike, and scores every contract-minute for anomalies.
5. **Explains** the session in natural language with an AI analyst.

## Features

| Layer | What it does |
|---|---|
| **Live collector** | Polls Polygon's options snapshot with full pagination, keeps ATM ± N strikes for expiries within N days, appends to a daily CSV, prints IV-spike alerts in the terminal, and sleeps outside US market hours. |
| **Insights engine** | Per-snapshot ATM IV, 1%-OTM put-minus-call skew, put/call volume ratio, call vs put flow, spike counts, unusual-volume z-scores. Infers the underlying price from the 0.5-delta crossing when it wasn't recorded. |
| **ML: spike forecaster** | `HistGradientBoostingClassifier` predicts whether each contract's IV will spike at the **next** snapshot, using 13 engineered features (IV momentum and volatility, volume share, moneyness, \|delta\|, gamma, DTE, time of day, spot return). Uses a chronological train/test split with permutation feature importance. |
| **ML: anomaly detection** | `IsolationForest` scores every contract-minute, surfacing unusual IV/volume combinations that a fixed threshold misses. |
| **AI analyst** | Sends a compact, numbers-only summary to Claude (`claude-opus-5-5`), which returns a structured desk note: Summary, Volatility, Flow, Anomalies, Model read-out, Caveats. |
| **Dashboard** | Streamlit + Plotly: KPI tiles, price/IV/skew timeline, volatility smile per snapshot, IV and volume heatmaps by strike × time, spike bubble chart, ML metrics, anomaly explorer and AI brief, with CSV export. |
| **CLI** | `iv-spike collect · analyze · report · brief · dashboard` |

## Architecture

```mermaid
flowchart LR
    P[Polygon.io<br/>options snapshot] -->|paginated, every 60s| C[collector.py]
    C -->|append-only CSV| L[(data/live)]
    R[(data/raw<br/>historical logs)] --> D[datasets.py<br/>normalize · clean · infer spot]
    L --> D
    D --> A[analytics.py<br/>IV % change · volume flow · spikes]
    A --> I[insights.py<br/>ATM IV · skew · put/call]
    A --> M[ml.py<br/>features · IsolationForest · GBM forecaster]
    I --> PL[pipeline.py]
    M --> PL
    PL --> UI[dashboard.py<br/>Streamlit]
    PL --> CLI[cli.py]
    PL -->|stats only| AI[ai_analyst.py<br/>Claude]
    AI --> UI
```

## Quick start

```bash
git clone https://github.com/SurajGangwani0711/iv-spike-monitor.git
cd iv-spike-monitor
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env          # add POLYGON_API_KEY (and optionally ANTHROPIC_API_KEY)
iv-spike dashboard            # opens http://localhost:8501 on the bundled sample data
```

The repository ships with four real capture sessions in `data/raw/`, so the dashboard, analysis and models work right away without any API key.

## Usage

```bash
# Live collection: IWM, ATM ± 4 strikes, expiries within 7 days, every 60 s during market hours
iv-spike collect
iv-spike collect --ticker QQQ --strikes 6 --max-dte 2 --threshold 15
iv-spike collect --once             # single snapshot (handy for cron / testing)

# Analysis of any log (.xlsx or .csv)
iv-spike analyze data/raw/qqq_2026-01-02.xlsx
iv-spike report  data/raw/iwm_2025-12-30.xlsx -o spikes.xlsx   # Excel of spike rows only
iv-spike brief   data/raw/qqq_2026-01-02.xlsx                  # AI desk note (needs ANTHROPIC_API_KEY)

# Dashboard
iv-spike dashboard
```

Example `analyze` output:

```text
== QQQ  (data/raw/qqq_2026-01-02.xlsx)
  snapshots              59
  spot_start             621.93
  spot_end               613.42
  atm_iv_start           0.1469
  atm_iv_end             0.0744
  total_iv_spikes        170
  most_spiking_strikes   {'put 617': 13, 'put 616': 11, 'call 617': 10, ...}

== Spike forecaster (next-snapshot, chronological split)
  ROC-AUC 0.704 | PR-AUC 0.236 | base rate 0.084
```

## Model results

The forecaster is trained on the first 70 % of each session and evaluated on the last 30 %, so it never sees the future it is scored on.

| Session | Snapshots | Test base rate | ROC-AUC | PR-AUC | Lift over base rate |
|---|---:|---:|---:|---:|---:|
| IWM 2025-12-30 (0DTE) | 75 | 13.6 % | **0.80** | 0.30 | 2.2× |
| IWM 2025-12-31 (0DTE) | 41 | 1.0 % | **0.94** | 0.18 | 18× |
| QQQ 2026-01-02 (0DTE) | 59 | 8.4 % | **0.70** | 0.24 | 2.8× |

In every session the strongest predictor is **\|delta\|** (how close a contract is to the money), followed by the contract's **IV level**, its **recent IV volatility** and **gamma**. Near-the-money 0DTE contracts reprice violently as expiry approaches. Each session covers a single day, so treat these as a proof of concept; the collector is there to build a multi-week dataset.

## AI analyst

`ai_analyst.py` sends Claude a compact JSON summary (headline stats, a down-sampled trend, the largest IV moves, the top anomalies and the model scores). It never sends the raw chain. The system prompt requires every claim to be grounded in the supplied numbers and forbids trade recommendations. Requests use adaptive thinking at `medium` effort and enable server-side refusal fallbacks (`fallbacks="default"`). Without `ANTHROPIC_API_KEY` the rest of the app works normally and the AI tab explains how to enable it.

## Project structure

```text
iv-spike-monitor/
├── src/iv_spike_monitor/
│   ├── config.py           # settings from env / .env
│   ├── polygon_client.py   # Polygon REST client (pagination, key masking)
│   ├── collector.py        # live polling loop, market-hours aware, append-only CSV
│   ├── datasets.py         # load + normalize logs, clean bad IVs, infer spot
│   ├── analytics.py        # strike window, volume flow, IV % change, spike report
│   ├── insights.py         # ATM IV, skew, put/call, unusual volume, headline stats
│   ├── ml.py               # feature engineering, IsolationForest, GBM forecaster
│   ├── pipeline.py         # one-call analysis used by CLI + dashboard
│   ├── ai_analyst.py       # Claude-generated desk note
│   ├── dashboard.py        # Streamlit app
│   └── cli.py              # `iv-spike` command
├── tests/                  # pytest suite (analytics, spot inference, collector, ML e2e)
├── data/
│   ├── raw/                # captured sessions (IWM, QQQ, AAPL)
│   └── live/               # collector output (git-ignored)
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Data

| File | Underlying | Session | Snapshots | Notes |
|---|---|---|---:|---|
| `iwm_2025-12-30.xlsx` | IWM | 30 Dec 2025 | 75 | 0DTE + next expiry; spot inferred from deltas |
| `iwm_2025-12-31.xlsx` | IWM | 31 Dec 2025 | 41 | Captured before pagination existed, so only deep-OTM puts are present |
| `qqq_2026-01-02.xlsx` | QQQ | 2 Jan 2026 | 59 | Strike-windowed capture with recorded spot |
| `aapl_2025-12-31.xlsx` | AAPL | 31 Dec 2025 | 1 | Single full-chain snapshot |

Columns follow Polygon's snapshot schema flattened with dots (`details.strike_price`, `greeks.delta`, `day.volume`, ...). Older column names (`log_timestamp`, `fmp_spot_price`, `stock_price_c`, `delta`, ...) are mapped automatically. Market data © Polygon.io / Massive, included for research and demonstration.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `POLYGON_API_KEY` | – | Required for `collect`. Needs an options plan; a stocks plan is optional, and spot falls back to the chain. |
| `ANTHROPIC_API_KEY` | – | Optional; enables `brief` and the AI tab. |
| `TICKER` | `IWM` | Underlying to collect. |
| `POLL_SECONDS` | `60` | Seconds between snapshots. |
| `IV_THRESHOLD_PCT` | `19` | IV % move that counts as a spike. |
| `STRIKES_EACH_SIDE` | `4` | Strikes kept above and below ATM. |
| `MAX_DTE` | `7` | Only expiries within this many days. |

## Engineering notes: what the rewrite fixed

This project started as three standalone scripts. The review found and fixed:

- **Hard-coded API keys** in source. Keys now come from the environment / `.env`, and they are masked in error messages.
- **Only the first 250 contracts** were ever fetched because pagination (`next_url`) was ignored. This is why one capture has no near-the-money puts.
- **Spot price was always empty**: the FMP `v3/quote` endpoint used is a legacy API. Spot now comes from Polygon, with fallbacks to the chain's own underlying price and then a delta-based estimate.
- **History could be wiped**: any calculation error caused the whole Excel file to be overwritten with just the latest minute. Writes are now append-only CSV.
- **Cross-day comparisons**: volume and IV changes compared the first snapshot of a day with the previous day's close. Comparisons are now per contract, per session.
- **Placeholder IVs** (Polygon returns `20.0` = 2000 % or ~0 for unpriceable contracts) produced spikes of millions of percent. These are now treated as missing.
- **Inconsistent thresholds** (`19` vs `0.19`) and a column called `delta` that actually held volume change. Both are unified (`iv_threshold_pct`, `volume_change`).
- Runs only during US market hours; adds tests, packaging and CI.

## Disclaimer

For research and education only. Nothing here is investment advice.

## License

[MIT](LICENSE)
