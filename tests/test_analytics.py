import pandas as pd
import pytest

from iv_spike_monitor.analytics import (
    add_flow_metrics,
    normalize_columns,
    select_strike_window,
    spike_report,
)


def test_strike_window_centres_on_atm():
    chain = pd.DataFrame({"details.strike_price": range(90, 111)})
    window = select_strike_window(chain, spot=100.4, each_side=2)
    assert sorted(window["details.strike_price"]) == [98, 99, 100, 101, 102]


def test_strike_window_clips_at_chain_edge():
    chain = pd.DataFrame({"details.strike_price": [100, 101, 102]})
    window = select_strike_window(chain, spot=99, each_side=4)
    assert sorted(window["details.strike_price"]) == [100, 101, 102]


def test_flow_metrics_per_contract(chain_log):
    df = add_flow_metrics(chain_log, iv_threshold_pct=19)
    call = df[df["details.ticker"] == "O:XC"].reset_index(drop=True)
    assert call["volume_change"].tolist() == [0, 50, 25, 0]
    assert call["iv_pct_change"].iloc[1] == pytest.approx(25.0)
    assert call["iv_spike"].tolist() == [False, True, False, False]


def test_new_session_is_not_compared_with_previous_day(chain_log):
    df = add_flow_metrics(chain_log, iv_threshold_pct=19)
    next_day = df[df["timestamp"].dt.day == 6]
    # Volume resets overnight; that must not show up as a negative flow or IV spike
    assert (next_day["volume_change"] == 0).all()
    assert next_day["iv_pct_change"].isna().all()
    assert not next_day["iv_spike"].any()


def test_legacy_columns_are_normalized():
    legacy = pd.DataFrame({"log_timestamp": ["2025-12-30 13:47"], "fmp_spot_price": [1.0]})
    df = normalize_columns(legacy)
    assert {"timestamp", "spot_price"} <= set(df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


def test_spike_report_returns_only_spikes(chain_log):
    report = spike_report(chain_log.rename(columns={"timestamp": "log_timestamp"}), 19)
    assert len(report) == 2  # call +25%, put -33%
    assert (report["iv_pct_change"].abs() > 19).all()
