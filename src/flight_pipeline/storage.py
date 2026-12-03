"""Storage abstraction for a bronze/silver/gold data lake, on local disk or AWS S3.

Use a URI like `data/lake` (local) or `s3://my-bucket/flights` (requires boto3 and
AWS credentials in the environment). Tables are written as Parquet when pyarrow is
installed, CSV otherwise.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd


def _parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


class Storage:
    def __init__(self, uri: str, fmt: str | None = None):
        self.uri = uri.rstrip("/")
        self.is_s3 = self.uri.startswith("s3://")
        self.fmt = fmt or ("parquet" if _parquet_available() else "csv")
        if self.is_s3:
            import boto3

            bucket, _, prefix = self.uri[5:].partition("/")
            self.bucket, self.prefix = bucket, prefix
            self.s3 = boto3.client("s3")

    def _key(self, layer: str, name: str) -> str:
        return f"{layer}/{name}.{self.fmt}"

    def write(self, df: pd.DataFrame, layer: str, name: str) -> str:
        buf = io.BytesIO()
        if self.fmt == "parquet":
            df.to_parquet(buf, index=False)
        else:
            df.to_csv(buf, index=False)
        key = self._key(layer, name)
        if self.is_s3:
            full = f"{self.prefix}/{key}" if self.prefix else key
            self.s3.put_object(Bucket=self.bucket, Key=full, Body=buf.getvalue())
            return f"s3://{self.bucket}/{full}"
        path = Path(self.uri) / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.getvalue())
        return str(path)

    def read(self, layer: str, name: str) -> pd.DataFrame:
        key = self._key(layer, name)
        if self.is_s3:
            full = f"{self.prefix}/{key}" if self.prefix else key
            data = self.s3.get_object(Bucket=self.bucket, Key=full)["Body"].read()
        else:
            data = (Path(self.uri) / key).read_bytes()
        if self.fmt == "parquet":
            return pd.read_parquet(io.BytesIO(data))
        df = pd.read_csv(io.BytesIO(data))
        if "flight_date" in df.columns:
            df["flight_date"] = pd.to_datetime(df["flight_date"])
        return df
