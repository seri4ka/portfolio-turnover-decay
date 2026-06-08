# Portfolio Turnover under Decay Operators

This repository contains replication materials for the paper:

**Turnover Control for Stochastic Portfolio-Weight Processes under Decay Operators**  
Nikita Chadromtsev and Sergey Yakunin

## Overview

The paper develops an analytical and computational framework for modelling portfolio turnover under smoothing, or decay, operators. Turnover is defined as the expected absolute one-period increment of a stochastic portfolio-weight process. The repository provides code for synthetic experiments, empirical turnover calculations, covariance-based turnover proxies, decay-operator construction, and reproduction of the main figures and tables.

## Main components

- Closed-form turnover validation for stationary Gaussian AR(1) portfolio-weight processes;
- turnover comparison between no decay, linear decay, and optimal admissible decay;
- robustness checks under non-Gaussian innovations;
- empirical turnover-proxy evaluation on cryptocurrency market data;
- scripts for reproducing figures and LaTeX tables used in the manuscript.

## Repository structure

```text
src/        Core Python functions for decay operators, turnover, covariance proxies, and optimization
scripts/    Reproducibility scripts used to generate outputs
figures/    Figures used in the manuscript
tables/     LaTeX tables used in the manuscript
data/       Data documentation and processed replication outputs
paper/      Manuscript PDF and citation information
```

## Installation

The code was tested with Python 3.10+.

```bash
git clone https://github.com/<your-username>/portfolio-turnover-decay.git
cd portfolio-turnover-decay
pip install -r requirements.txt
```

Alternatively, using conda:

```bash
conda env create -f environment.yml
conda activate turnover-decay
```

## Reproducing the results

To reproduce the synthetic experiments and regenerate the main figures and tables, run:

```bash
python reproduce_all.py
```

Individual experiments can be run separately:

```bash
python scripts/01_run_gaussian_ar1.py
python scripts/02_run_optimal_decay_synthetic.py
python scripts/03_run_nongaussian_robustness.py
python scripts/04_run_empirical_crypto.py
python scripts/05_make_tables_and_figures.py
```

The synthetic experiments are fully generated from code. The empirical-market-data script relies on processed empirical outputs included in `data/processed/` or on locally reconstructed raw market data. To reconstruct hourly cryptocurrency OHLCV data from the public Binance Spot API, run:

```bash
python scripts/00_download_binance_hourly.py --start 2021-01-01 --end 2024-06-30 --make-panels
```

This creates per-symbol raw CSV files under `data/raw/binance_hourly/` and close/volume panels under `data/processed/`.

## Data

The synthetic datasets used in the paper are generated directly by the scripts in `scripts/`.

The empirical experiments are based on hourly cryptocurrency market data obtained from public market-data sources. Raw market data are not redistributed in this repository. The processed output files needed to reproduce the manuscript figures and tables are included under `data/processed/` where redistribution is appropriate. Additional replication materials are available from the corresponding author upon reasonable request.

## Manuscript outputs

The `paper/` directory contains the submitted manuscript PDF and a BibTeX citation stub. The LaTeX source package for journal submission is maintained separately from this replication repository.

## Citation

If you use this repository, please cite:

```bibtex
@article{ChadromtsevYakunin2026TurnoverDecay,
  title   = {Turnover Control for Stochastic Portfolio-Weight Processes under Decay Operators},
  author  = {Chadromtsev, Nikita and Yakunin, Sergey},
  year    = {2026},
  note    = {Manuscript submitted for publication}
}
```

## License

The code in this repository is released under the MIT License.
