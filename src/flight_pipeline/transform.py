"""Transform: clean the raw (bronze) data into an analysis-ready silver table, then
build the gold star schema for BI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flight_pipeline.schema import DELAY_CAUSES, DELAY_THRESHOLD_MIN, NUMERIC, RANGES


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["flight_date"] = pd.to_datetime(df["flight_date"])
    for col in NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["carrier", "origin", "dest"]:
        df[col] = df[col].astype(str).str.strip().str.upper()

    key = ["flight_date", "carrier", "flight_number", "origin", "dest", "crs_dep_time"]
    df = df.drop_duplicates(subset=key)
    df = df[df["origin"] != df["dest"]]
    lo, hi = RANGES["distance"]
    df = df[df["distance"].between(lo, hi)]
    df.loc[df["cancelled"] == 1, ["arr_delay", "dep_delay"]] = np.nan
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["flight_date"].dt.year
    df["month"] = df["flight_date"].dt.month
    df["day_of_week"] = df["flight_date"].dt.dayofweek  # 0 = Monday
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["dep_hour"] = (df["crs_dep_time"] // 100).clip(0, 23).astype(int)
    df["time_of_day"] = pd.cut(
        df["dep_hour"], bins=[-1, 5, 11, 17, 21, 24],
        labels=["night", "morning", "afternoon", "evening", "night_late"],
    ).astype(str).replace("night_late", "night")
    df["route"] = df["origin"] + "-" + df["dest"]
    df["distance_band"] = pd.cut(
        df["distance"], bins=[0, 500, 1000, 2000, 10000],
        labels=["<500", "500-1000", "1000-2000", ">2000"],
    ).astype(str)

    df["is_delayed"] = (df["arr_delay"] >= DELAY_THRESHOLD_MIN).astype("Int64")
    df.loc[df["arr_delay"].isna(), "is_delayed"] = pd.NA

    causes = [c for c in DELAY_CAUSES if c in df.columns]
    if causes:
        df["main_delay_cause"] = (
            df[causes].fillna(0).idxmax(axis=1).str.replace("_delay", "", regex=False)
        )
        df.loc[df[causes].fillna(0).sum(axis=1) == 0, "main_delay_cause"] = "none"
    df["status"] = np.select(
        [df["cancelled"] == 1, df["diverted"] == 1, df["is_delayed"].fillna(0) == 1],
        ["cancelled", "diverted", "delayed"], default="on_time",
    )
    return df


def build_star_schema(silver: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Gold layer: one fact table and three dimensions, ready for Power BI."""
    dim_date = (
        silver[["flight_date"]].drop_duplicates().sort_values("flight_date")
        .assign(
            date_key=lambda d: d["flight_date"].dt.strftime("%Y%m%d").astype(int),
            year=lambda d: d["flight_date"].dt.year,
            month=lambda d: d["flight_date"].dt.month,
            month_name=lambda d: d["flight_date"].dt.month_name(),
            day_of_week=lambda d: d["flight_date"].dt.dayofweek,
            day_name=lambda d: d["flight_date"].dt.day_name(),
            is_weekend=lambda d: d["flight_date"].dt.dayofweek.isin([5, 6]).astype(int),
        )
    )
    airports = pd.Index(sorted(set(silver["origin"]) | set(silver["dest"])))
    dim_airport = pd.DataFrame({"airport_code": airports})
    dim_carrier = pd.DataFrame({"carrier_code": sorted(silver["carrier"].unique())})

    fact_cols = [
        "flight_date", "carrier", "flight_number", "origin", "dest", "route", "dep_hour",
        "time_of_day", "distance", "distance_band", "dep_delay", "arr_delay", "taxi_out",
        "cancelled", "diverted", "is_delayed", "status", "main_delay_cause", *DELAY_CAUSES,
    ]
    fact = silver[[c for c in fact_cols if c in silver.columns]].copy()
    fact.insert(0, "date_key", fact["flight_date"].dt.strftime("%Y%m%d").astype(int))
    fact.insert(0, "flight_id", np.arange(1, len(fact) + 1))
    return {"fact_flights": fact, "dim_date": dim_date, "dim_airport": dim_airport,
            "dim_carrier": dim_carrier}
