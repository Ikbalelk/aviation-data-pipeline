"""Extract: download monthly BTS files and read them (zip or csv) into the raw schema."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from flight_pipeline.schema import BTS_COLUMNS

BTS_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)


def download_bts(year: int, month: int, dest_dir: str | Path = "data/raw") -> Path:
    """Download one month of US domestic flights (~500k rows) from the Bureau of
    Transportation Statistics."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"bts_{year}_{month:02d}.zip"
    if not path.exists():
        url = BTS_URL.format(year=year, month=month)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(path, "wb") as f:
            f.write(resp.read())
    return path


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read a BTS zip/csv (or an already-renamed csv) and keep the known columns."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            with z.open(name) as f:
                df = pd.read_csv(f, low_memory=False)
    else:
        df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns=BTS_COLUMNS)
    keep = [c for c in BTS_COLUMNS.values() if c in df.columns]
    return df[keep]


def read_many(paths: list[str | Path]) -> pd.DataFrame:
    return pd.concat([read_raw(p) for p in paths], ignore_index=True)
