#!/usr/bin/env python3
"""Figures of the comparison between the three training conditions.

Usage:
    python scripts/plot_conditions.py --results docs/results/three-conditions
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
# Teacher, name in the evaluation results, label, color.
CONDITIONS = [
    ("none", "Student (no teacher)", "No teacher", "#2a78d6"),
    ("random", "Student (random teacher)", "Random markets", "#1baf7a"),
    ("ppo", "Student (learned teacher)", "Learned teacher", "#eda100"),
]
SCENARIOS = {
    "normal": "Normal market",
    "momentum_herding": "Momentum herding",
    "liquidity_withdrawal": "Liquidity withdrawal",
    "crisis_regime": "Crisis regime",
    "flash_crash": "Flash crash",
    "correlation_breakdown": "Correlation breakdown",
    "high_fees": "High fees",
    # Several manipulators, whose stale orders reward frequent trading.
    "manipulator_dominance": "Manipulator dominance*",
    "mixed_stress": "Mixed stress*",
    "adversarial_population": "Adversarial population*",
}
NUM_AFFECTED = 3


def plot_training(history: pl.DataFrame, path: Path) -> None:
    """Sharpe ratio on the reference episodes during training, one line per run."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (teacher, _, label, color) in zip(axes, CONDITIONS, strict=True):
        runs = history.filter(pl.col("teacher") == teacher)
        for seed in sorted(set(runs["train_seed"])):
            run = runs.filter(pl.col("train_seed") == seed).sort("iteration")
            ax.plot(run["iteration"], run["reference_sharpe"], color=color, lw=1.6)
        ax.set_title(label, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Iteration", color=MUTED)
        ax.set_xlim(0, 600)
    axes[0].set_ylabel("Sharpe ratio, reference markets", color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_scenarios(results: pl.DataFrame, path: Path) -> None:
    """Mean Sharpe ratio per scenario; small dots are single training seeds."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    rows = np.arange(len(SCENARIOS))[::-1].astype(float)
    rows[:-NUM_AFFECTED] += 0.6
    equal = results.filter(pl.col("baseline") == "EqualWeight")
    for row, scenario in zip(rows, SCENARIOS, strict=True):
        mean = equal.filter(pl.col("scenario") == scenario)["sharpe"].mean()
        ax.plot([mean, mean], [row - 0.36, row + 0.36], color=INK, lw=2)
    offsets = (0.22, 0.0, -0.22)
    for offset, (_, name, label, color) in zip(offsets, CONDITIONS, strict=True):
        runs = results.filter(pl.col("baseline") == name)
        means = runs.group_by("scenario", "train_seed").agg(pl.col("sharpe").mean())
        for row, scenario in zip(rows, SCENARIOS, strict=True):
            values = means.filter(pl.col("scenario") == scenario)["sharpe"].to_numpy()
            y = np.full(len(values), row + offset)
            ax.scatter(values, y, s=14, color=color, alpha=0.55, lw=0, zorder=3)
            ax.scatter(
                values.mean(),
                row + offset,
                s=70,
                color=color,
                edgecolor="white",
                lw=1.2,
                zorder=4,
                label=label if scenario == "normal" else None,
            )
    random = results.filter(pl.col("baseline") == "RandomWeight")
    values = [
        random.filter(pl.col("scenario") == scenario)["sharpe"].mean()
        for scenario in SCENARIOS
    ]
    ax.scatter(
        values, rows, s=45, marker="D", facecolor="white", edgecolor=INK, zorder=5,
        label="Random trading",
    )
    ax.axhline(NUM_AFFECTED - 0.2, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.plot([], [], color=INK, lw=2, label="Equal weight")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(rows, SCENARIOS.values())
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlabel(
        "Sharpe ratio (large: mean, small: training seeds)\n"
        "* several manipulators: inflated for frequent trading",
        color=MUTED,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncols=5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Read the results and write both figures next to them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    folder = parser.parse_args().results
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    plot_training(
        pl.read_csv(folder / "training_history.csv"), folder / "training.png"
    )
    plot_scenarios(pl.read_csv(folder / "raw_results.csv"), folder / "scenarios.png")


if __name__ == "__main__":
    main()
