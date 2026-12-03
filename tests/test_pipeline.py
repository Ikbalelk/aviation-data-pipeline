import pandas as pd
import pytest

from flight_pipeline import anomalies, model, quality, transform
from flight_pipeline.extract import read_raw
from flight_pipeline.pipeline import run
from flight_pipeline.sample_data import generate_flights
from flight_pipeline.schema import BTS_COLUMNS
from flight_pipeline.storage import Storage


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return generate_flights(n_days=40, flights_per_day=300, seed=7)


@pytest.fixture(scope="module")
def silver(raw) -> pd.DataFrame:
    return transform.add_features(transform.clean(raw))


# ---------- extract ----------
def test_read_raw_renames_bts_columns(tmp_path):
    inverse = {v: k for k, v in BTS_COLUMNS.items()}
    sample = generate_flights(n_days=2, flights_per_day=20).rename(columns=inverse)
    sample["UnusedColumn"] = 1
    path = tmp_path / "bts.csv"
    sample.to_csv(path, index=False)
    df = read_raw(path)
    assert "flight_date" in df.columns and "UnusedColumn" not in df.columns


# ---------- quality ----------
def test_quality_detects_injected_defects(raw):
    res = {r.name: r for r in quality.run_checks(raw)}
    assert not res["unique_flight_key"].passed and res["unique_flight_key"].failed_rows == 5
    assert not res["range_distance"].passed
    quality.enforce(list(res.values()))  # warnings only: must not raise


def test_quality_blocks_missing_columns(raw):
    with pytest.raises(quality.DataQualityError):
        quality.enforce(quality.run_checks(raw.drop(columns=["origin"])))


def test_quality_blocks_too_many_nulls(raw):
    bad = raw.copy()
    bad.loc[: len(bad) // 2, "carrier"] = None
    with pytest.raises(quality.DataQualityError):
        quality.enforce(quality.run_checks(bad))


# ---------- transform ----------
def test_clean_removes_defects(raw, silver):
    assert len(silver) == len(raw) - 5 - 3
    assert (silver["distance"] > 0).all()
    assert quality.run_checks(silver)[0].passed


def test_features(silver):
    assert set(silver["time_of_day"]) <= {"night", "morning", "afternoon", "evening"}
    assert silver.loc[silver["cancelled"] == 1, "is_delayed"].isna().all()
    late = silver["arr_delay"] >= 15
    assert (silver.loc[late, "is_delayed"] == 1).all()
    assert set(silver["status"]) == {"on_time", "delayed", "cancelled", "diverted"}


def test_star_schema_keys(silver):
    gold = transform.build_star_schema(silver)
    fact = gold["fact_flights"]
    assert fact["flight_id"].is_unique
    assert set(fact["date_key"]) <= set(gold["dim_date"]["date_key"])
    assert set(fact["origin"]) <= set(gold["dim_airport"]["airport_code"])
    assert set(fact["carrier"]) <= set(gold["dim_carrier"]["carrier_code"])


# ---------- anomalies ----------
def test_detects_injected_disruptions(raw, silver):
    anom = anomalies.detect(silver)
    flagged = set(zip(anom.loc[anom["is_anomaly"] == 1, "flight_date"], anom.loc[anom["is_anomaly"] == 1, "origin"]))
    truth = set(raw.attrs["disruptions"])
    assert len(truth & flagged) / len(truth) >= 0.8
    # flagged airport-days are a small minority
    assert anom["is_anomaly"].mean() < 0.1


# ---------- model ----------
def test_no_leakage_features():
    forbidden = {"dep_delay", "arr_delay", "taxi_out", "dep_time", "arr_time", "weather_delay"}
    assert not forbidden & set(model.FEATURES)


def test_chronological_split(silver):
    train, test = model.chronological_split(silver, 0.2)
    assert train["flight_date"].max() < test["flight_date"].min()


def test_models_beat_baseline(silver):
    res = model.benchmark(silver)
    board = res.leaderboard.set_index("model")
    assert res.best_name != "baseline_majority"
    assert board.loc[res.best_name, "pr_auc"] > board.loc["baseline_majority", "pr_auc"]
    assert board.loc[res.best_name, "roc_auc"] > 0.55


# ---------- end to end ----------
def test_storage_roundtrip(tmp_path, silver):
    s = Storage(str(tmp_path), fmt="csv")
    s.write(silver.head(50), "silver", "x")
    back = s.read("silver", "x")
    assert len(back) == 50 and pd.api.types.is_datetime64_any_dtype(back["flight_date"])


def test_full_run_writes_powerbi_files(tmp_path, raw):
    run(raw, lake=str(tmp_path / "lake"), powerbi_dir=str(tmp_path / "pbi"),
        models_dir=str(tmp_path / "models"))
    files = {p.name for p in (tmp_path / "pbi").iterdir()}
    assert {"fact_flights.csv", "dim_date.csv", "airport_day_anomalies.csv",
            "delay_predictions.csv", "model_leaderboard.csv"} <= files
    assert (tmp_path / "models" / "delay_model.joblib").exists()
