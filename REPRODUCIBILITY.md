# Reproducibility notes

This repository is designed as a replication package for the manuscript "Turnover Control for Stochastic Portfolio-Weight Processes under Decay Operators".

## Synthetic experiments

The synthetic experiments are fully reproducible from the Python scripts. They use fixed pseudo-random seeds and generate stationary AR(1) portfolio-weight processes under Gaussian and non-Gaussian innovations.

Run:

```bash
python scripts/01_run_gaussian_ar1.py
python scripts/02_run_optimal_decay_synthetic.py
python scripts/03_run_nongaussian_robustness.py
```

## Empirical experiments

The empirical section uses hourly cryptocurrency market data from public market-data sources. Raw data are not redistributed. Processed output files used for the manuscript are stored under `data/processed/` when permitted. The script `scripts/04_run_empirical_crypto.py` summarizes these processed outputs and can be extended to use locally downloaded raw data.

## Expected outputs

The repository includes manuscript figures in `figures/` and LaTeX tables in `tables/`. The script `scripts/05_make_tables_and_figures.py` checks that the expected outputs are available.
## Reconstructing public Binance OHLCV data

The repository includes a downloader for hourly Binance Spot kline data:

```bash
python scripts/00_download_binance_hourly.py --start 2021-01-01 --end 2024-06-30 --make-panels
```

The script downloads one CSV file per symbol to `data/raw/binance_hourly/` and can build close and volume panels under `data/processed/`. No API key is required. Binance API availability may depend on the user's jurisdiction and network.

