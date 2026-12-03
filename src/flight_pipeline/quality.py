"""Data quality checks. Each check returns a result; 'critical' failures stop the
pipeline, 'warning' ones are reported and the offending rows are handled in transform."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd

from flight_pipeline.schema import RANGES, REQUIRED


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str  # "critical" | "warning"
    failed_rows: int
    detail: str


class DataQualityError(RuntimeError):
    pass


def run_checks(df: pd.DataFrame, max_null_rate: float = 0.05) -> list[CheckResult]:
    results: list[CheckResult] = []

    missing = [c for c in REQUIRED if c not in df.columns]
    results.append(CheckResult("schema_required_columns", not missing, "critical", 0,
                               f"missing: {missing}" if missing else "ok"))
    if missing:
        return results

    results.append(CheckResult("not_empty", len(df) > 0, "critical", 0, f"{len(df)} rows"))

    for col in REQUIRED:
        n = int(df[col].isna().sum())
        rate = n / max(len(df), 1)
        results.append(CheckResult(f"nulls_{col}", rate <= max_null_rate, "critical", n,
                                   f"null rate {rate:.2%}"))

    key = ["flight_date", "carrier", "flight_number", "origin", "dest", "crs_dep_time"]
    dups = int(df.duplicated(subset=key).sum())
    results.append(CheckResult("unique_flight_key", dups == 0, "warning", dups,
                               f"{dups} duplicated flights"))

    for col, (lo, hi) in RANGES.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        bad = int(((values < lo) | (values > hi)).sum())
        results.append(CheckResult(f"range_{col}", bad == 0, "warning", bad,
                                   f"{bad} values outside [{lo}, {hi}]"))

    same = int((df["origin"] == df["dest"]).sum())
    results.append(CheckResult("origin_differs_from_dest", same == 0, "warning", same,
                               f"{same} flights with origin == dest"))

    if "arr_delay" in df.columns:
        incoherent = int((df["cancelled"].eq(1) & df["arr_delay"].notna()).sum())
        results.append(CheckResult("cancelled_without_arrival", incoherent == 0, "warning",
                                   incoherent, f"{incoherent} cancelled flights with an arrival delay"))
    return results


def enforce(results: list[CheckResult]) -> None:
    failed = [r for r in results if not r.passed and r.severity == "critical"]
    if failed:
        raise DataQualityError("; ".join(f"{r.name}: {r.detail}" for r in failed))


def report(results: list[CheckResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in results])
