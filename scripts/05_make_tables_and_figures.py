"""Convenience script that checks whether expected figures and tables exist."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FIGURES = [
    "figure_1_ar1_theoretical_vs_empirical_turnover.png",
    "figure_2_ar1_relative_error_heatmap.png",
    "figure_3_optimal_decay_profiles_synthetic.png",
    "figure_4_synthetic_turnover_by_decay_rule.png",
    "figure_5_nongaussian_robustness_boxplot.png",
    "figure_6_crypto_observed_vs_predicted_turnover.png",
    "figure_7_crypto_turnover_by_decay_rule.png",
    "figure_8_crypto_example_optimal_decay_profiles.png",
    "figure_9_target_vs_realized_turnover.png",
]
EXPECTED_TABLES = [
    "table_0_crypto_dataset_summary.tex",
    "table_1_ar1_relative_error_summary.tex",
    "table_2_synthetic_decay_rule_comparison.tex",
    "table_3_nongaussian_robustness_summary.tex",
    "table_4_crypto_market_error_summary.tex",
    "table_5_target_turnover_calibration_summary.tex",
]


def main() -> None:
    missing = []
    for name in EXPECTED_FIGURES:
        if not (ROOT / "figures" / name).exists():
            missing.append(f"figures/{name}")
    for name in EXPECTED_TABLES:
        if not (ROOT / "tables" / name).exists():
            missing.append(f"tables/{name}")
    if missing:
        print("Missing expected outputs:")
        for item in missing:
            print(f"  - {item}")
    else:
        print("All expected manuscript figures and tables are present.")


if __name__ == "__main__":
    main()
