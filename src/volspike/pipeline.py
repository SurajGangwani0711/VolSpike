"""End-to-end analysis of one snapshot log, shared by the CLI and the dashboard."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import datasets, insights, ml


@dataclass
class Analysis:
    ticker: str
    rows: pd.DataFrame  # enriched + features + anomaly scores
    summary: pd.DataFrame  # one row per snapshot
    stats: dict
    forecast: ml.ForecastResult

    @property
    def spikes(self) -> pd.DataFrame:
        return self.rows[self.rows["iv_spike"]]

    @property
    def anomalies(self) -> pd.DataFrame:
        return self.rows[self.rows["is_anomaly"]].sort_values("anomaly_score", ascending=False)


def analyze(path: str | Path, iv_threshold_pct: float = 19.0) -> Analysis:
    raw = datasets.read_snapshots(path)
    rows = insights.enrich(raw, iv_threshold_pct)
    summary = insights.snapshot_summary(rows)
    rows = ml.score_anomalies(ml.build_features(rows))
    return Analysis(
        ticker=datasets.underlying(raw),
        rows=rows,
        summary=summary,
        stats=insights.headline_stats(rows, summary),
        forecast=ml.train_spike_forecaster(rows),
    )


def brief_context(a: Analysis, iv_threshold_pct: float) -> dict:
    """The compact, numbers-only payload sent to the AI analyst."""
    cols = ["timestamp", "details.ticker", "implied_volatility", "iv_pct_change", "volume_change"]
    f = a.forecast
    return {
        "underlying": a.ticker,
        "iv_spike_threshold_pct": iv_threshold_pct,
        "headline": a.stats,
        "snapshot_trend": a.summary.iloc[:: max(len(a.summary) // 12, 1)]
        .round(4)
        .to_dict("records"),
        "largest_iv_moves": a.spikes.reindex(
            a.spikes["iv_pct_change"].abs().sort_values(ascending=False).index
        )[cols]
        .head(8)
        .round(4)
        .to_dict("records"),
        "ml_anomalies": a.anomalies[cols + ["anomaly_score"]].head(8).round(4).to_dict("records"),
        "spike_forecaster": {
            "roc_auc": round(f.roc_auc, 3),
            "pr_auc": round(f.pr_auc, 3),
            "test_base_rate": round(f.base_rate, 3),
            "top_features": f.importance.head(5).round(4).to_dict(),
            "note": f.note,
        },
    }
