from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iv_spike_monitor import datasets, insights, ml
from iv_spike_monitor.collector import market_is_open
from iv_spike_monitor.datasets import infer_spot

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_infer_spot_interpolates_delta_crossing():
    df = pd.DataFrame({
        "timestamp": pd.Timestamp("2026-01-05 10:00"),
        "details.contract_type": "call",
        "details.expiration_date": pd.Timestamp("2026-01-05"),
        "details.strike_price": [99, 100, 101],
        "greeks.delta": [0.9, 0.6, 0.2],
    })
    # 0.5 sits a quarter of the way from 100 (0.6) to 101 (0.2)
    assert infer_spot(df).iloc[0] == pytest.approx(100.25)


def test_infer_spot_refuses_degenerate_chains():
    df = pd.DataFrame({
        "timestamp": pd.Timestamp("2026-01-05 10:00"),
        "details.contract_type": "call",
        "details.expiration_date": pd.Timestamp("2026-01-05"),
        "details.strike_price": [99, 100],
        "greeks.delta": [0.999, 0.001],  # expired chain - no information about spot
    })
    assert np.isnan(infer_spot(df).iloc[0])


def test_market_hours():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    assert market_is_open(datetime(2026, 1, 5, 10, 0, tzinfo=ny))
    assert not market_is_open(datetime(2026, 1, 5, 17, 0, tzinfo=ny))
    assert not market_is_open(datetime(2026, 1, 3, 11, 0, tzinfo=ny))  # Saturday


@pytest.mark.skipif(not (RAW / "qqq_2026-01-02.xlsx").exists(), reason="sample data missing")
def test_end_to_end_on_sample_data():
    df = insights.enrich(datasets.read_snapshots(RAW / "qqq_2026-01-02.xlsx"), 19)
    summary = insights.snapshot_summary(df)
    assert summary["spot_price"].notna().all()
    assert summary["atm_iv"].between(0.01, 1).all()

    feats = ml.score_anomalies(ml.build_features(df))
    assert feats["is_anomaly"].any()
    result = ml.train_spike_forecaster(feats)
    assert result.model is not None
    assert result.roc_auc > 0.5  # better than chance on held-out future snapshots
