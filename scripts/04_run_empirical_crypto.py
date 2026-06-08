"""Empirical-turnover summary script.

This public replication package does not redistribute raw cryptocurrency market data.
If processed empirical output files are available under data/processed, this script
summarizes them and regenerates the manuscript-level tables. If raw data are placed
under data/raw by the user, this script can be extended to rebuild weight processes.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd

FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
OUT_DIR = ROOT / "data" / "processed"


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    TAB_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUT_DIR / "crypto_market_decay_results.csv"
    data_summary_path = OUT_DIR / "crypto_data_summary.csv"
    if not results_path.exists():
        raise FileNotFoundError(
            "crypto_market_decay_results.csv is not available. Place processed empirical "
            "results under data/processed or extend this script with your data-retrieval logic."
        )
    df = pd.read_csv(results_path)

    numeric_cols = df.select_dtypes("number").columns.tolist()
    if numeric_cols:
        summary = df[numeric_cols].describe().T
        summary.to_csv(OUT_DIR / "crypto_market_error_summary_regenerated.csv")

    # Try to generate generic figures from recognized columns; otherwise keep shipped figures.
    if {"empirical_turnover", "predicted_turnover"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(df["empirical_turnover"], df["predicted_turnover"], s=20)
        lims = [min(df["empirical_turnover"].min(), df["predicted_turnover"].min()),
                max(df["empirical_turnover"].max(), df["predicted_turnover"].max())]
        ax.plot(lims, lims, linewidth=1)
        ax.set_xlabel("Empirical turnover")
        ax.set_ylabel("Predicted turnover")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "figure_6_crypto_observed_vs_predicted_turnover.png", dpi=300)
        plt.close(fig)

    if data_summary_path.exists():
        data_summary = pd.read_csv(data_summary_path)
        with open(TAB_DIR / "table_0_crypto_dataset_summary.tex", "w", encoding="utf-8") as f:
            f.write(data_summary.to_latex(index=False))


if __name__ == "__main__":
    main()
