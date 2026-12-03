"""Static figures for the README / quick analysis (matplotlib).

    python -m flight_pipeline.report --pbi powerbi/data --out docs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, GREY, RED = "#2563eb", "#9ca3af", "#dc2626"


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def make_figures(pbi_dir: str | Path, out_dir: str | Path) -> list[Path]:
    pbi_dir, out_dir = Path(pbi_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fact = pd.read_csv(pbi_dir / "fact_flights.csv")
    anom = pd.read_csv(pbi_dir / "airport_day_anomalies.csv", parse_dates=["flight_date"])
    board = pd.read_csv(pbi_dir / "model_leaderboard.csv")
    paths = []

    # 1. Delay rate by scheduled departure hour
    fig, ax = plt.subplots(figsize=(8, 4))
    rate = fact.dropna(subset=["is_delayed"]).groupby("dep_hour")["is_delayed"].mean() * 100
    ax.bar(rate.index, rate.values, color=BLUE)
    ax.set_xticks(rate.index)
    ax.set_xticklabels([f"{h}h" for h in rate.index], fontsize=8)
    ax.set_xlabel("Heure de départ programmée")
    ax.set_ylabel("% vols en retard (≥ 15 min)")
    _style(ax, "Le retard s'accumule au fil de la journée")
    paths.append(out_dir / "delay_by_hour.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 2. Anomalies: daily mean delay per airport-day, anomalies highlighted
    fig, ax = plt.subplots(figsize=(8, 4))
    normal = anom[anom["is_anomaly"] == 0]
    flagged = anom[anom["is_anomaly"] == 1]
    ax.scatter(normal["flight_date"], normal["mean_dep_delay"], s=10, color=GREY, label="normal")
    ax.scatter(flagged["flight_date"], flagged["mean_dep_delay"], s=30, color=RED, label="anomalie")
    for _, r in flagged.nlargest(4, "mean_dep_delay").iterrows():
        ax.annotate(r["origin"], (r["flight_date"], r["mean_dep_delay"]), xytext=(4, 2),
                    textcoords="offset points", fontsize=8)
    ax.set_ylabel("Retard moyen au départ (min)")
    ax.legend(frameon=False)
    _style(ax, "Journées anormales par aéroport")
    fig.autofmt_xdate()
    paths.append(out_dir / "anomalies.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 3. Model benchmark
    fig, ax = plt.subplots(figsize=(8, 3.5))
    b = board.sort_values("pr_auc")
    colors = [GREY if m == "baseline_majority" else BLUE for m in b["model"]]
    ax.barh(b["model"], b["pr_auc"], color=colors)
    for y, v in enumerate(b["pr_auc"]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("PR AUC (jeu de test chronologique)")
    _style(ax, "Benchmark des modèles de prédiction du retard")
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    paths.append(out_dir / "model_benchmark.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pbi", default="powerbi/data")
    p.add_argument("--out", default="docs/figures")
    a = p.parse_args()
    for path in make_figures(a.pbi, a.out):
        print(path)
