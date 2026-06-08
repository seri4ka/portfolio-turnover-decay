"""Compare no decay, linear decay, and optimal admissible decay on synthetic data."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.decay_operators import linear_decay
from src.optimization import optimal_admissible_decay
from src.synthetic_models import simulate_gaussian_ar1
from src.turnover import apply_decay, empirical_turnover, increment_covariance

FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
OUT_DIR = ROOT / "data" / "processed"


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    TAB_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n = 24
    phis = [0.0, 0.3, 0.6, 0.9]
    rows = []
    profiles = []

    for phi in phis:
        w = simulate_gaussian_ar1(phi, length=80_000, seed=int(phi * 1000 + 42))
        d_lin = linear_decay(n)
        sigma = increment_covariance(w, n)
        d_opt = optimal_admissible_decay(sigma)
        no_decay = empirical_turnover(w)
        lin_turnover = empirical_turnover(apply_decay(w, d_lin))
        opt_turnover = empirical_turnover(apply_decay(w, d_opt))
        rows.append({
            "phi": phi,
            "no_decay": no_decay,
            "linear_decay": lin_turnover,
            "optimal_decay": opt_turnover,
            "opt_reduction_pct": 100.0 * (lin_turnover - opt_turnover) / lin_turnover,
        })
        for i, weight in enumerate(d_opt):
            profiles.append({"phi": phi, "lag": i, "weight": weight})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "synthetic_decay_rule_comparison_full.csv", index=False)
    pd.DataFrame(profiles).to_csv(OUT_DIR / "synthetic_optimal_decay_profiles.csv", index=False)

    # Figure 3
    fig, ax = plt.subplots(figsize=(8, 5))
    for phi in phis:
        p = pd.DataFrame(profiles)
        sub = p[p["phi"] == phi]
        ax.plot(sub["lag"], sub["weight"], marker="o", markersize=3, label=fr"$\phi={phi}$")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Optimal admissible decay weight")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_3_optimal_decay_profiles_synthetic.png", dpi=300)
    plt.close(fig)

    # Figure 4
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(phis))
    width = 0.25
    ax.bar(x - width, df["no_decay"], width=width, label="No decay")
    ax.bar(x, df["linear_decay"], width=width, label="Linear decay")
    ax.bar(x + width, df["optimal_decay"], width=width, label="Optimal decay")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in phis])
    ax.set_xlabel(r"AR(1) coefficient $\phi$")
    ax.set_ylabel("Empirical turnover")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_4_synthetic_turnover_by_decay_rule.png", dpi=300)
    plt.close(fig)

    table = df.rename(columns={
        "phi": r"$\phi$",
        "no_decay": "No decay",
        "linear_decay": "Linear decay",
        "optimal_decay": "Optimal decay",
        "opt_reduction_pct": "Opt. reduction (\\%)",
    })
    with open(TAB_DIR / "table_2_synthetic_decay_rule_comparison.tex", "w", encoding="utf-8") as f:
        f.write(table.to_latex(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
