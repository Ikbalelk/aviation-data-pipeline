"""Anomaly detection on airport-days (one row per origin airport and date).

Two complementary detectors:
- robust z-score (median / MAD) of the daily mean delay and cancellation rate,
  computed per airport so that a chronically congested hub is not flagged every day;
- Isolation Forest on the multivariate daily profile (delay, cancellations, taxi-out,
  share of delayed flights), which catches unusual combinations.
A day is an anomaly when either detector fires.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["mean_dep_delay", "cancel_rate", "mean_taxi_out", "delayed_share"]


def airport_day_profile(silver: pd.DataFrame, min_flights: int = 10) -> pd.DataFrame:
    g = silver.groupby(["origin", "flight_date"])
    prof = g.agg(
        flights=("carrier", "size"),
        mean_dep_delay=("dep_delay", "mean"),
        cancel_rate=("cancelled", "mean"),
        mean_taxi_out=("taxi_out", "mean"),
        delayed_share=("is_delayed", lambda s: s.dropna().astype(float).mean() if s.notna().any() else 0.0),
    ).reset_index()
    prof = prof[prof["flights"] >= min_flights].copy()
    prof[FEATURES] = prof[FEATURES].astype(float).fillna(prof[FEATURES].astype(float).median())
    return prof


def _robust_z(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    scale = 1.4826 * mad if mad > 0 else (s.std() or 1.0)
    return (s - med) / scale


def detect(
    silver: pd.DataFrame, contamination: float = 0.02, z_threshold: float = 4.0,
    random_state: int = 42,
) -> pd.DataFrame:
    prof = airport_day_profile(silver)
    prof["z_delay"] = prof.groupby("origin")["mean_dep_delay"].transform(_robust_z)
    prof["z_cancel"] = prof.groupby("origin")["cancel_rate"].transform(_robust_z)
    z_flag = (prof["z_delay"] > z_threshold) | (prof["z_cancel"] > z_threshold)

    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state)
    X = prof[FEATURES].to_numpy()
    iso_flag = iso.fit_predict(X) == -1
    prof["anomaly_score"] = -iso.score_samples(X)  # higher = more abnormal

    prof["is_anomaly"] = (z_flag | iso_flag).astype(int)
    prof["reason"] = np.select(
        [
            (prof["z_delay"] > z_threshold) & (prof["z_cancel"] > z_threshold),
            prof["z_delay"] > z_threshold,
            prof["z_cancel"] > z_threshold,
            iso_flag,
        ],
        ["delays + cancellations", "abnormal delays", "abnormal cancellations",
         "unusual operational profile"],
        default="",
    )
    return prof.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
