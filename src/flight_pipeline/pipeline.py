"""Orchestration: extract -> quality -> bronze -> silver -> gold -> anomalies -> model -> Power BI.

    python -m flight_pipeline.pipeline --sample                  # synthetic data, offline
    python -m flight_pipeline.pipeline --bts 2024-01 2024-02     # real BTS data
    python -m flight_pipeline.pipeline --bts 2024-01 --lake s3://my-bucket/flights
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from flight_pipeline import anomalies, model, quality, transform
from flight_pipeline.extract import download_bts, read_many
from flight_pipeline.sample_data import generate_flights
from flight_pipeline.storage import Storage

log = logging.getLogger("flight_pipeline")


def run(raw: pd.DataFrame, lake: str = "data/lake", powerbi_dir: str = "powerbi/data",
        models_dir: str = "models", train_model: bool = True) -> dict:
    t0 = time.perf_counter()
    store = Storage(lake)

    # 1. Quality gate on raw data
    checks = quality.run_checks(raw)
    qreport = quality.report(checks)
    for r in checks:
        if not r.passed:
            log.warning("DQ %-28s %s", r.name, r.detail)
    quality.enforce(checks)

    # 2. Bronze: raw data as received
    store.write(raw, "bronze", "flights_raw")

    # 3. Silver: cleaned + features
    silver = transform.add_features(transform.clean(raw))
    store.write(silver, "silver", "flights")
    log.info("silver: %d rows (%d removed)", len(silver), len(raw) - len(silver))

    # 4. Gold: star schema
    gold = transform.build_star_schema(silver)
    for name, table in gold.items():
        store.write(table, "gold", name)

    # 5. Anomalies
    anom = anomalies.detect(silver)
    store.write(anom, "gold", "airport_day_anomalies")
    log.info("anomalies: %d airport-days flagged", int(anom["is_anomaly"].sum()))

    outputs = {"silver": silver, "gold": gold, "anomalies": anom, "quality": qreport}

    # 6. Delay model
    if train_model:
        res = model.benchmark(silver)
        model.save(res, models_dir)
        _, test = model.chronological_split(silver.dropna(subset=["is_delayed"]))
        preds = model.predict(res.best_model, test, res.threshold)
        store.write(preds, "gold", "delay_predictions")
        log.info("best model: %s\n%s", res.best_name, res.leaderboard.to_string(index=False))
        outputs.update(leaderboard=res.leaderboard, predictions=preds)

    # 7. Power BI export (CSV is the most portable format for Power BI Desktop)
    out = Path(powerbi_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in gold.items():
        table.to_csv(out / f"{name}.csv", index=False)
    anom.to_csv(out / "airport_day_anomalies.csv", index=False)
    qreport.to_csv(out / "data_quality_report.csv", index=False)
    if train_model:
        outputs["predictions"].to_csv(out / "delay_predictions.csv", index=False)
        outputs["leaderboard"].to_csv(out / "model_leaderboard.csv", index=False)

    log.info("pipeline finished in %.1fs", time.perf_counter() - t0)
    return outputs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Aviation data pipeline")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sample", action="store_true", help="use synthetic data")
    src.add_argument("--bts", nargs="+", metavar="YYYY-MM", help="BTS months to download")
    src.add_argument("--files", nargs="+", help="local BTS zip/csv files")
    p.add_argument("--lake", default="data/lake", help="local path or s3://bucket/prefix")
    p.add_argument("--powerbi-dir", default="powerbi/data")
    p.add_argument("--no-model", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.sample:
        raw = generate_flights()
    elif args.bts:
        paths = [download_bts(int(m[:4]), int(m[5:7])) for m in args.bts]
        raw = read_many(paths)
    else:
        raw = read_many(args.files)
    run(raw, args.lake, args.powerbi_dir, train_model=not args.no_model)


if __name__ == "__main__":
    main()
