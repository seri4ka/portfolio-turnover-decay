"""Run the main replication scripts in sequence.

The synthetic experiments are fully reproducible from code. Empirical-market-data
outputs are regenerated when processed data are available under data/processed.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "scripts/01_run_gaussian_ar1.py",
    "scripts/02_run_optimal_decay_synthetic.py",
    "scripts/03_run_nongaussian_robustness.py",
    "scripts/04_run_empirical_crypto.py",
    "scripts/05_make_tables_and_figures.py",
]


def run(script: str) -> None:
    print(f"\n=== Running {script} ===")
    subprocess.run([sys.executable, str(ROOT / script)], check=True)


def main() -> None:
    for script in SCRIPTS:
        run(script)
    print("\nReplication scripts completed.")


if __name__ == "__main__":
    main()
