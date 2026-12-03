"""Synthetic flights in the BTS schema, for tests, CI and offline demos.

The generator reproduces realistic patterns so that the models have signal to learn:
evening flights and congested hubs are delayed more, some carriers are less punctual,
delays propagate through the day, and a few airport-days suffer weather disruptions
(the "anomalies" the detector should find).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AIRPORTS = {  # code: congestion factor
    "ATL": 1.3, "ORD": 1.5, "DFW": 1.2, "DEN": 1.2, "LAX": 1.1, "JFK": 1.4,
    "SFO": 1.3, "SEA": 0.9, "MSP": 0.9, "BOS": 1.1, "PHX": 0.8, "MIA": 1.0,
}
CARRIERS = {"AA": 1.1, "DL": 0.8, "UA": 1.0, "WN": 1.2, "B6": 1.4, "AS": 0.7}


def generate_flights(
    n_days: int = 60, flights_per_day: int = 400, start: str = "2024-01-01",
    seed: int = 42, n_disruptions: int = 6,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    airports = list(AIRPORTS)
    carriers = list(CARRIERS)
    dates = pd.date_range(start, periods=n_days, freq="D")
    n = n_days * flights_per_day

    day_idx = np.repeat(np.arange(n_days), flights_per_day)
    origin = rng.choice(airports, n)
    dest = rng.choice(airports, n)
    same = origin == dest
    dest[same] = [airports[(airports.index(o) + 1) % len(airports)] for o in origin[same]]
    carrier = rng.choice(carriers, n, p=[0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
    dep_hour = rng.choice(np.arange(5, 23), n)
    dep_min = rng.choice([0, 15, 30, 45], n)
    crs_dep = dep_hour * 100 + dep_min
    distance = rng.integers(150, 2800, n)
    crs_elapsed = (distance / 7.5 + 35).round()
    arr_total = dep_hour * 60 + dep_min + crs_elapsed
    crs_arr = ((arr_total // 60) % 24) * 100 + arr_total % 60

    # Weather disruptions on random airport-days
    disrupted = set()
    for _ in range(n_disruptions):
        disrupted.add((int(rng.integers(n_days)), str(rng.choice(airports))))
    weather_hit = np.array([(d, o) in disrupted for d, o in zip(day_idx, origin)])

    dow = dates[day_idx].dayofweek.to_numpy()
    mu = (
        2
        + 1.2 * (dep_hour - 5)                               # delay propagation over the day
        + 8 * (np.vectorize(AIRPORTS.get)(origin) - 1)       # hub congestion
        + 10 * (np.vectorize(CARRIERS.get)(carrier) - 1)     # carrier punctuality
        + 4 * np.isin(dow, [4, 6])                           # Friday / Sunday peaks
    )
    base = rng.gamma(shape=1.2, scale=np.clip(mu, 1, None))
    early = rng.random(n) < 0.45
    dep_delay = np.where(early, -rng.integers(0, 10, n), base)
    weather_delay = np.where(weather_hit, rng.gamma(3, 40, n), 0)
    dep_delay = np.round(dep_delay + weather_delay)

    taxi_out = rng.integers(8, 30, n) + np.where(weather_hit, 15, 0)
    taxi_in = rng.integers(3, 15, n)
    actual_elapsed = crs_elapsed + rng.normal(0, 8, n).round() + (taxi_out - 18)
    arr_delay = np.round(dep_delay + (actual_elapsed - crs_elapsed))

    cancel_p = 0.012 + np.where(weather_hit, 0.25, 0)
    cancelled = (rng.random(n) < cancel_p).astype(int)
    diverted = ((rng.random(n) < 0.002) & (cancelled == 0)).astype(int)

    dep_total = dep_hour * 60 + dep_min + dep_delay
    dep_time = (((dep_total // 60) % 24) * 100 + dep_total % 60).astype(float)
    arr_total_act = dep_total + actual_elapsed
    arr_time = (((arr_total_act // 60) % 24) * 100 + arr_total_act % 60).astype(float)

    df = pd.DataFrame({
        "flight_date": dates[day_idx], "carrier": carrier,
        "flight_number": rng.integers(100, 6000, n), "tail_number": [f"N{x}" for x in rng.integers(100, 999, n)],
        "origin": origin, "dest": dest, "crs_dep_time": crs_dep, "dep_time": dep_time,
        "dep_delay": dep_delay.astype(float), "taxi_out": taxi_out.astype(float),
        "taxi_in": taxi_in.astype(float), "crs_arr_time": crs_arr.astype(int),
        "arr_time": arr_time, "arr_delay": arr_delay.astype(float),
        "cancelled": cancelled, "diverted": diverted, "crs_elapsed_time": crs_elapsed,
        "actual_elapsed_time": actual_elapsed, "distance": distance.astype(float),
    })

    # Delays and times are missing for cancelled / diverted flights, as in BTS
    gone = df["cancelled"] == 1
    df.loc[gone, ["dep_time", "dep_delay", "taxi_out", "arr_time", "arr_delay", "taxi_in", "actual_elapsed_time"]] = np.nan
    df.loc[df["diverted"] == 1, ["arr_time", "arr_delay", "taxi_in", "actual_elapsed_time"]] = np.nan

    # Cause breakdown only for flights arriving >= 15 min late (BTS convention)
    late = df["arr_delay"] >= 15
    for col in ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]:
        df[col] = np.nan
    w = np.where(weather_hit, np.minimum(weather_delay, df["arr_delay"].clip(lower=0)), 0)
    rest = (df["arr_delay"].clip(lower=0) - w)
    df.loc[late, "weather_delay"] = w[late]
    df.loc[late, "carrier_delay"] = (rest * 0.35).round()[late]
    df.loc[late, "nas_delay"] = (rest * 0.25).round()[late]
    df.loc[late, "security_delay"] = 0.0
    df.loc[late, "late_aircraft_delay"] = (rest - (rest * 0.35).round() - (rest * 0.25).round())[late]

    # A few data-quality defects, like real feeds have
    dup = df.sample(5, random_state=seed)
    df = pd.concat([df, dup], ignore_index=True)
    df.loc[df.sample(3, random_state=seed + 1).index, "distance"] = -1
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    # ground truth for the anomaly detector: (date, airport) pairs that were disrupted
    df.attrs["disruptions"] = sorted((dates[d], a) for d, a in disrupted)
    return df
