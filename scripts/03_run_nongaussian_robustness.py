"""Robustness checks for covariance-based turnover proxy with non-Gaussian innovations."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.decay_operators import linear_decay
from src.synthetic_models import simulate_ar1_with_innovations
from src.turnover import apply_decay, empirical_turnover, increment_covariance, covariance_turnover_proxy

FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
OUT_DIR = ROOT / "data" / "processed"


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    TAB_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    distributions = {
        "Gaussian": lambda m: rng.normal(size=m),
        "Student-t(5)": lambda m: rng.standard_t(df=5, size=m),
        "Laplace": lambda m: rng.laplace(size=m),
    }
    ns = [2, 5, 12, 24, 48]
    rows = []
    length = 60_000
    phi = 0.6

    for name, generator in distributions.items():
        for rep in range(20):
            innovations = generator(length - 1)
            w = simulate_ar1_with_innovations(phi, innovations)
            for n in ns:
                d = linear_decay(n)
                sigma = increment_covariance(w, n)
                pred = covariance_turnover_proxy(d, sigma)
                emp = empirical_turnover(apply_decay(w, d))
                rows.append({
                    "distribution": name,
                    "replication": rep,
                    "decay_length": n,
                    "predicted_turnover": pred,
                    "empirical_turnover": emp,
                    "relative_error": abs(pred - emp) / emp,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "nongaussian_robustness_full.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    data = [df[df["distribution"] == name]["relative_error"].values * 100 for name in distributions]
    ax.boxplot(data, labels=list(distributions.keys()))
    ax.set_ylabel("Relative error (%)")
    ax.set_xlabel("Innovation distribution")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_5_nongaussian_robustness_boxplot.png", dpi=300)
    plt.close(fig)

    summary = (df.groupby("distribution")["relative_error"].agg(mean="mean", median="median", max="max") * 100.0)
    table = summary.reset_index().rename(columns={
        "distribution": "Innovation distribution",
        "mean": "Mean error (\\%)",
        "median": "Median error (\\%)",
        "max": "Maximum error (\\%)",
    })
    with open(TAB_DIR / "table_3_nongaussian_robustness_summary.tex", "w", encoding="utf-8") as f:
        f.write(table.to_latex(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
