"""Streamlit dashboard. Run with `iv-spike dashboard` or `streamlit run src/iv_spike_monitor/dashboard.py`."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

if __package__ in (None, ""):  # launched via `streamlit run path/to/dashboard.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iv_spike_monitor import ai_analyst  # noqa: E402
from iv_spike_monitor.datasets import list_datasets  # noqa: E402
from iv_spike_monitor.pipeline import analyze, brief_context  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
st.set_page_config(page_title="IV Spike Monitor", page_icon="📈", layout="wide")

CALL, PUT = "#2563eb", "#ea580c"
CONTRACT_COLORS = {"call": CALL, "put": PUT}


@st.cache_data(show_spinner="Crunching the options chain...")
def load(path: str, threshold: float, mtime: float):
    return analyze(path, threshold)


def pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.1%}"


# ---------- Sidebar ----------
st.sidebar.title("📈 IV Spike Monitor")
files = list_datasets()
if not files:
    st.info("No snapshot logs found in data/raw or data/live. Run `iv-spike collect` first.")
    st.stop()

path = st.sidebar.selectbox("Snapshot log", files, format_func=lambda p: f"{p.parent.name}/{p.name}")
threshold = st.sidebar.slider("IV spike threshold (%)", 5.0, 50.0, 19.0, 1.0)
st.sidebar.caption(
    "A spike is a contract whose implied volatility moved more than the threshold "
    "between two consecutive snapshots."
)

a = load(str(path), threshold, path.stat().st_mtime)
rows, summary, stats, fc = a.rows, a.summary, a.stats, a.forecast

st.title(f"{a.ticker} options volatility monitor")
st.caption(f"{stats['window']}  ·  {stats['snapshots']} snapshots  ·  {stats['contracts']} contracts")

k = st.columns(5)
k[0].metric("Spot", f"${stats['spot_end']:,.2f}", f"{stats['spot_end'] - stats['spot_start']:+.2f}")
k[1].metric(
    "ATM IV",
    pct(stats["atm_iv_end"]),
    None if pd.isna(stats["atm_iv_start"]) else f"{(stats['atm_iv_end'] - stats['atm_iv_start']) * 100:+.1f} pts",
)
k[2].metric("Put/Call volume", f"{stats['put_call_ratio_end']:.2f}")
k[3].metric("IV spikes", f"{stats['total_iv_spikes']:,}", f"{stats['spike_rate_pct']}% of rows", delta_color="off")
k[4].metric("ML anomalies", f"{len(a.anomalies):,}")

tab_overview, tab_surface, tab_flow, tab_spikes, tab_ml, tab_ai = st.tabs(
    ["Overview", "Volatility smile", "Flow", "Spikes", "ML models", "AI analyst"]
)

# ---------- Overview ----------
with tab_overview:
    if len(summary) < 2:
        st.info("This log holds a single snapshot - time-series views need two or more.")
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("Underlying price", "ATM implied volatility & skew", "IV spikes per snapshot"),
    )
    fig.add_trace(go.Scatter(x=summary.timestamp, y=summary.spot_price, name="Spot", line_color="#111827"), 1, 1)
    fig.add_trace(go.Scatter(x=summary.timestamp, y=summary.atm_iv, name="ATM IV", line_color=CALL), 2, 1)
    fig.add_trace(go.Scatter(x=summary.timestamp, y=summary["skew"], name="Put-call skew", line=dict(color=PUT, dash="dot")), 2, 1)
    fig.add_trace(go.Bar(x=summary.timestamp, y=summary.iv_spikes, name="Spikes", marker_color="#dc2626"), 3, 1)
    fig.update_layout(height=640, hovermode="x unified", legend=dict(orientation="h", y=1.08))
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Skew = IV of a put 1% below spot minus a call 1% above it. Positive skew means "
        "downside protection is priced richer than upside."
    )

# ---------- Volatility smile ----------
with tab_surface:
    times = summary.timestamp.tolist()
    priced = summary.loc[summary.atm_iv.notna(), "timestamp"]
    default = priced.iloc[-1] if len(priced) else times[-1]
    ts = st.select_slider("Snapshot", options=times, value=default, format_func=lambda t: t.strftime("%H:%M:%S"))
    snap = rows[(rows.timestamp == ts) & rows.implied_volatility.between(0.001, 3)]
    expiries = sorted(snap["details.expiration_date"].dt.date.unique())
    if not expiries:
        st.info("No priceable contracts in this snapshot (the chain may have expired).")
        expiry = None
    elif len(expiries) > 1:
        expiry = st.radio("Expiry", expiries, horizontal=True)
    else:
        expiry = expiries[0]
    snap = snap[snap["details.expiration_date"].dt.date == expiry]
    fig = px.line(
        snap.sort_values("details.strike_price"), x="details.strike_price", y="implied_volatility",
        color="details.contract_type", markers=True, color_discrete_map=CONTRACT_COLORS,
        labels={"details.strike_price": "Strike", "implied_volatility": "Implied volatility", "details.contract_type": ""},
        title=f"Volatility smile · expiry {expiry}",
    )
    spot = snap.spot_price.iloc[0] if len(snap) else np.nan
    if not pd.isna(spot):
        fig.add_vline(x=spot, line_dash="dash", line_color="#6b7280", annotation_text=f"spot {spot:.2f}")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    heat = rows[rows["details.contract_type"] == st.radio("Heatmap side", ["call", "put"], horizontal=True)]
    pivot = heat.pivot_table(index="details.strike_price", columns="timestamp", values="implied_volatility")
    pivot = pivot[(pivot.median(axis=1) < 3)]  # drop deep-ITM rows with meaningless IV
    fig = px.imshow(pivot, aspect="auto", origin="lower", color_continuous_scale="Viridis",
                    labels=dict(x="Time", y="Strike", color="IV"), title="Implied volatility by strike over time")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Flow ----------
with tab_flow:
    c1, c2 = st.columns(2)
    flow = summary.melt("timestamp", ["call_flow", "put_flow"], var_name="side", value_name="contracts")
    flow["side"] = flow.side.str.replace("_flow", "")
    c1.plotly_chart(
        px.bar(flow, x="timestamp", y="contracts", color="side", color_discrete_map=CONTRACT_COLORS,
               title="New contracts traded per snapshot"),
        use_container_width=True,
    )
    c2.plotly_chart(
        px.line(summary, x="timestamp", y="put_call_ratio", title="Put/call volume ratio (front expiry)")
        .add_hline(y=1, line_dash="dot", line_color="#6b7280"),
        use_container_width=True,
    )
    vol = rows.pivot_table(index="details.strike_price", columns="timestamp", values="volume_change", aggfunc="sum")
    st.plotly_chart(
        px.imshow(vol, aspect="auto", origin="lower", color_continuous_scale="Blues",
                  labels=dict(x="Time", y="Strike", color="Contracts"), title="Where the volume went (calls + puts)"),
        use_container_width=True,
    )

# ---------- Spikes ----------
with tab_spikes:
    spikes = a.spikes
    if spikes.empty:
        st.info("No IV moves above the threshold in this log.")
    else:
        fig = px.scatter(
            spikes, x="timestamp", y="details.strike_price", size=spikes.iv_pct_change.abs().clip(upper=300),
            color="details.contract_type", color_discrete_map=CONTRACT_COLORS,
            hover_data={"details.ticker": True, "iv_pct_change": ":.1f", "volume_change": True},
            labels={"details.strike_price": "Strike", "details.contract_type": ""},
            title="IV spikes by time and strike (bubble size = % move)",
        )
        if summary.spot_price.notna().any():
            fig.add_trace(go.Scatter(x=summary.timestamp, y=summary.spot_price, name="Spot", line_color="#111827"))
        st.plotly_chart(fig, use_container_width=True)
        cols = ["timestamp", "details.ticker", "details.contract_type", "details.strike_price",
                "implied_volatility", "iv_pct_change", "day.volume", "volume_change"]
        st.dataframe(spikes[cols].sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("Download spikes (CSV)", spikes[cols].to_csv(index=False), f"{a.ticker}_iv_spikes.csv")

# ---------- ML ----------
with tab_ml:
    st.subheader("Next-snapshot IV-spike forecaster")
    st.caption(
        "Gradient-boosted trees predict whether each contract's IV will spike at the next "
        "snapshot. Trained on the first 70% of the session and scored on the last 30% "
        "(chronological split, so no look-ahead)."
    )
    if fc.note:
        st.warning(fc.note)
    else:
        m = st.columns(4)
        m[0].metric("ROC-AUC", f"{fc.roc_auc:.3f}", help="0.5 = coin flip, 1.0 = perfect ranking")
        m[1].metric("PR-AUC", f"{fc.pr_auc:.3f}", f"{fc.pr_auc / fc.base_rate:.1f}x base rate" if fc.base_rate else None, delta_color="off")
        m[2].metric("Spike base rate", pct(fc.base_rate))
        m[3].metric("Train / test rows", f"{fc.train_rows:,} / {fc.test_rows:,}")
        c1, c2 = st.columns(2)
        imp = fc.importance.head(10)[::-1]
        c1.plotly_chart(
            px.bar(x=imp.values, y=imp.index, orientation="h", title="Permutation importance (drop in ROC-AUC)",
                   labels={"x": "importance", "y": ""}).update_traces(marker_color=CALL),
            use_container_width=True,
        )
        c2.markdown("**Highest-probability spikes in the test window**")
        c2.dataframe(fc.test_predictions.head(15), use_container_width=True, hide_index=True)

    st.subheader("Unsupervised anomaly detection")
    st.caption("Isolation Forest scores every contract-minute on IV, IV momentum, volume, moneyness and greeks.")
    fig = px.scatter(
        rows, x="iv_pct_change", y="log_volume_change", color="is_anomaly",
        color_discrete_map={True: "#dc2626", False: "#cbd5e1"}, opacity=0.7,
        hover_data=["details.ticker", "timestamp"],
        labels={"iv_pct_change": "IV % change", "log_volume_change": "log(1 + volume change)", "is_anomaly": "Anomaly"},
    )
    fig.update_xaxes(range=[-100, 150])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        a.anomalies[["timestamp", "details.ticker", "implied_volatility", "iv_pct_change", "volume_change", "anomaly_score"]].head(25),
        use_container_width=True, hide_index=True,
    )

# ---------- AI analyst ----------
with tab_ai:
    st.subheader("AI analyst brief")
    st.caption(f"Claude ({ai_analyst.MODEL}) reads the computed statistics and writes a desk note. Numbers only - no raw data leaves the app.")
    context = brief_context(a, threshold)
    if not ai_analyst.is_configured():
        st.info("Set `ANTHROPIC_API_KEY` in your environment or `.env` to enable AI briefs.")
    elif st.button("Generate brief", type="primary"):
        with st.spinner("Claude is reading the tape..."):
            st.session_state[f"brief:{path}:{threshold}"] = ai_analyst.generate_brief(context)
    if brief := st.session_state.get(f"brief:{path}:{threshold}"):
        st.markdown(brief)
    with st.expander("Context sent to the model"):
        st.json(context, expanded=False)
