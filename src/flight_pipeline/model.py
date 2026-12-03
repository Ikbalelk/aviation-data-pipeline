"""Delay prediction: will a flight arrive >= 15 minutes late?

Only information known *before departure* is used (schedule, carrier, airports,
distance, calendar). Departure delay, taxi-out or delay causes would leak the answer.

The split is chronological (train on the past, test on the most recent days) and
several models are benchmarked on ROC AUC, PR AUC and F1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

CATEGORICAL = ["carrier", "origin", "dest", "time_of_day"]
NUMERICAL = ["dep_hour", "day_of_week", "month", "is_weekend", "distance"]
FEATURES = CATEGORICAL + NUMERICAL
TARGET = "is_delayed"


def _onehot_pre() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CATEGORICAL),
        ("num", StandardScaler(), NUMERICAL),
    ])


def candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    ordinal = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERICAL),
    ])
    return {
        "baseline_majority": Pipeline([("pre", _onehot_pre()),
                                       ("clf", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([("pre", _onehot_pre()), ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced"))]),
        "random_forest": Pipeline([("pre", _onehot_pre()), ("clf", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced_subsample",
            n_jobs=-1, random_state=random_state))]),
        "hist_gradient_boosting": Pipeline([("pre", ordinal), ("clf", HistGradientBoostingClassifier(
            categorical_features=list(range(len(CATEGORICAL))), learning_rate=0.06,
            max_iter=400, early_stopping=True, class_weight="balanced",
            random_state=random_state))]),
    }


def chronological_split(df: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = np.sort(df["flight_date"].unique())
    cutoff = dates[int(len(dates) * (1 - test_frac))]
    return df[df["flight_date"] < cutoff], df[df["flight_date"] >= cutoff]


def _best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


@dataclass
class BenchmarkResult:
    leaderboard: pd.DataFrame
    best_name: str
    best_model: Pipeline
    threshold: float


def benchmark(silver: pd.DataFrame, test_frac: float = 0.2, random_state: int = 42) -> BenchmarkResult:
    data = silver.dropna(subset=[TARGET]).copy()
    data[TARGET] = data[TARGET].astype(int)
    train, test = chronological_split(data, test_frac)
    # validation = most recent part of train, used only to pick the decision threshold
    fit, val = chronological_split(train, 0.15)

    rows, fitted = [], {}
    for name, model in candidate_models(random_state).items():
        model.fit(fit[FEATURES], fit[TARGET])
        thr = _best_threshold(val[TARGET].to_numpy(), model.predict_proba(val[FEATURES])[:, 1])
        model.fit(train[FEATURES], train[TARGET])  # refit on the full training period
        p = model.predict_proba(test[FEATURES])[:, 1]
        y = test[TARGET].to_numpy()
        rows.append({
            "model": name,
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "f1": f1_score(y, p >= thr),
            "threshold": thr,
            "test_delay_rate": y.mean(),
        })
        fitted[name] = (model, thr)

    board = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).round(4).reset_index(drop=True)
    best = board.iloc[0]["model"]
    return BenchmarkResult(board, best, fitted[best][0], fitted[best][1])


def predict(model: Pipeline, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df[["flight_date", "carrier", "flight_number", "origin", "dest", "crs_dep_time"]].copy()
    out["delay_probability"] = model.predict_proba(df[FEATURES])[:, 1].round(4)
    out["predicted_delayed"] = (out["delay_probability"] >= threshold).astype(int)
    if TARGET in df.columns:
        out["actual_delayed"] = df[TARGET]
    return out


def save(result: BenchmarkResult, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.best_model, out_dir / "delay_model.joblib")
    (out_dir / "model_card.json").write_text(json.dumps({
        "model": result.best_name, "threshold": result.threshold, "features": FEATURES,
        "target": f"{TARGET} (arrival delay >= 15 min)",
        "leaderboard": result.leaderboard.to_dict(orient="records"),
    }, indent=2), encoding="utf-8")
    return out_dir
