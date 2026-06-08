"""Reproduce Gaussian AR(1) turnover-validation outputs."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.decay_operators import linear_decay
from src.synthetic_models import simulate_gaussian_ar1, theoretical_ar1_turnover_linear_decay
from src.turnover import apply_decay, empirical_turnover

FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
OUT_DIR = ROOT / "data" / "processed"


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    TAB_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    phis = np.round(np.arange(-0.95, 0.951, 0.05), 2)
    ns = [1, 2, 5, 12, 24, 48]
    rows = []
    length = 80_000

    for phi in phis:
        w = simulate_gaussian_ar1(float(phi), length=length, seed=int((phi + 1.0) * 10_000))
        for n in ns:
            d = linear_decay(n)
            wd = apply_decay(w, d)
            empirical = empirical_turnover(wd)
            theory = theoretical_ar1_turnover_linear_decay(float(phi), n)
            rows.append({
                "phi": phi,
                "decay_length": n,
                "empirical_turnover": empirical,
                "theoretical_turnover": theory,
                "relative_error": abs(theory - empirical) / empirical,
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ar1_turnover_validation_full.csv", index=False)

    # Figure 1
    fig, ax = plt.subplots(figsize=(8, 5))
    for n in [1, 5, 24, 48]:
        sub = df[df["decay_length"] == n]
        ax.scatter(sub["phi"], sub["empirical_turnover"], s=12, label=f"Empirical, n={n}")
        ax.plot(sub["phi"], sub["theoretical_turnover"], linewidth=1.2, label=f"Theory, n={n}")
    ax.set_xlabel(r"AR(1) coefficient $\phi$")
    ax.set_ylabel("Turnover")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_1_ar1_theoretical_vs_empirical_turnover.png", dpi=300)
    plt.close(fig)

    # Figure 2
    pivot = df.pivot(index="phi", columns="decay_length", values="relative_error")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower",
                   extent=[0, len(ns)-1, phis.min(), phis.max()])
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels(ns)
    ax.set_xlabel(r"Linear decay length $n$")
    ax.set_ylabel(r"AR(1) coefficient $\phi$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Relative error")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_2_ar1_relative_error_heatmap.png", dpi=300)
    plt.close(fig)

    summary = (df.groupby("decay_length")["relative_error"]
                 .agg(mean="mean", median="median", max="max") * 100.0)
    table = summary.reset_index().rename(columns={
        "decay_length": "Decay length",
        "mean": "Mean error (\\%)",
        "median": "Median error (\\%)",
        "max": "Maximum error (\\%)",
    })
    with open(TAB_DIR / "table_1_ar1_relative_error_summary.tex", "w", encoding="utf-8") as f:
        f.write(table.to_latex(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
