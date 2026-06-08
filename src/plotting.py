"""Plotting utilities for replication scripts."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_line_plot(df: pd.DataFrame, x: str, y_cols: list[str], output: str | Path,
                   xlabel: str | None = None, ylabel: str | None = None, title: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for col in y_cols:
        ax.plot(df[x], df[col], label=col)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def save_heatmap(values: np.ndarray, output: str | Path, xlabel: str, ylabel: str,
                 title: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(values, aspect="auto", origin="lower")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)
