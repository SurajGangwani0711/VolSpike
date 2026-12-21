"""Machine-learning layer: unsupervised anomaly scoring and an IV-spike forecaster."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES = [
    "implied_volatility",
    "iv_pct_change",
    "iv_vol_5",
    "iv_mom_5",
    "log_volume_change",
    "volume_share",
    "moneyness",
    "abs_delta",
    "greeks.gamma",
    "dte",
    "is_call",
    "minutes_into_session",
    "spot_return",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-contract time-series features. Expects `insights.enrich` output."""
    df = df.sort_values(["details.ticker", "timestamp"]).reset_index(drop=True)
    g = df.groupby(["details.ticker", df["timestamp"].dt.date])
    df["iv_vol_5"] = g["iv_pct_change"].transform(lambda s: s.rolling(5, min_periods=2).std())
    df["iv_mom_5"] = g["implied_volatility"].transform(lambda s: s.pct_change(5, fill_method=None) * 100)
    df["log_volume_change"] = np.log1p(df["volume_change"].clip(lower=0))
    snap_vol = df.groupby("timestamp")["volume_change"].transform("sum").replace(0, np.nan)
    df["volume_share"] = (df["volume_change"] / snap_vol).fillna(0)
    df["abs_delta"] = df["greeks.delta"].abs()
    df["is_call"] = (df["details.contract_type"] == "call").astype(int)
    open_ = df["timestamp"].dt.normalize() + pd.Timedelta(hours=9, minutes=30)
    df["minutes_into_session"] = (df["timestamp"] - open_).dt.total_seconds() / 60
    df["spot_return"] = df.groupby("details.ticker")["spot_price"].pct_change(fill_method=None) * 100
    # Target: does this contract spike at its next snapshot?
    df["spike_next"] = g["iv_spike"].shift(-1)
    return df


def score_anomalies(df: pd.DataFrame, contamination: float = 0.01) -> pd.DataFrame:
    """IsolationForest score per row; higher `anomaly_score` = more unusual."""
    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    model.fit(X)
    df = df.copy()
    df["anomaly_score"] = -model.score_samples(X)
    df["is_anomaly"] = model.predict(X) == -1
    return df


@dataclass
class ForecastResult:
    model: HistGradientBoostingClassifier | None
    roc_auc: float
    pr_auc: float
    base_rate: float
    train_rows: int
    test_rows: int
    importance: pd.Series
    test_predictions: pd.DataFrame
    note: str = ""


def train_spike_forecaster(df: pd.DataFrame, test_frac: float = 0.3) -> ForecastResult:
    """Predict next-snapshot IV spikes with a chronological train/test split.

    Splitting by time (not randomly) prevents the model from peeking at the
    future, which would make the scores look far better than they are.
    """
    data = df.dropna(subset=["spike_next"]).copy()
    data["spike_next"] = data["spike_next"].astype(bool)
    times = np.sort(data["timestamp"].unique())
    if len(times) < 10:
        return _empty_result(data, "Need at least 10 snapshots to train a forecaster.")

    cutoff = times[int(len(times) * (1 - test_frac))]
    train, test = data[data["timestamp"] < cutoff], data[data["timestamp"] >= cutoff]
    if train["spike_next"].nunique() < 2 or test["spike_next"].nunique() < 2:
        return _empty_result(data, "Not enough spike/no-spike examples in both splits.")

    X_train, X_test = train[FEATURES], test[FEATURES]
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42
    )
    model.fit(X_train, train["spike_next"])
    proba = model.predict_proba(X_test)[:, 1]

    perm = permutation_importance(
        model, X_test, test["spike_next"], scoring="roc_auc", n_repeats=5, random_state=42
    )
    preds = test[["timestamp", "details.ticker", "details.strike_price", "spike_next"]].copy()
    preds["spike_probability"] = proba
    return ForecastResult(
        model=model,
        roc_auc=float(roc_auc_score(test["spike_next"], proba)),
        pr_auc=float(average_precision_score(test["spike_next"], proba)),
        base_rate=float(test["spike_next"].mean()),
        train_rows=len(train),
        test_rows=len(test),
        importance=pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False),
        test_predictions=preds.sort_values("spike_probability", ascending=False),
    )


def _empty_result(data: pd.DataFrame, note: str) -> ForecastResult:
    return ForecastResult(
        model=None,
        roc_auc=np.nan,
        pr_auc=np.nan,
        base_rate=float(data["spike_next"].mean()) if len(data) else np.nan,
        train_rows=0,
        test_rows=0,
        importance=pd.Series(dtype=float),
        test_predictions=pd.DataFrame(),
        note=note,
    )
