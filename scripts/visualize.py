#!/usr/bin/env python3
"""Generate all 8 publication figures from evaluation results.

Usage:
    python scripts/visualize.py --results results/atsm-hpc-full/
    python scripts/visualize.py --results results/atsm-default/ --format pdf

Source: PLAN Part 14, Step 37
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atsm.viz.figures import (
    plot_head_to_head,
    plot_learning_curves,
    plot_radar_chart,
    plot_robustness_gap,
    plot_stress_heatmap,
    save_figure,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse args and generate figures."""
    parser = argparse.ArgumentParser(description="Generate ATSM paper figures")
    parser.add_argument(
        "--results", type=str, required=True,
        help="Path to results directory (containing raw_results.csv, summary.csv, etc.)",
    )
    parser.add_argument(
        "--runs", type=str, default=None,
        help="Directory with training runs, for the learning curves",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory for figures (default: results_dir/figures/)",
    )
    parser.add_argument(
        "--format", type=str, default="png", choices=["png", "pdf", "svg"],
        help="Figure output format",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    results_dir = Path(args.results)
    fig_dir = Path(args.output) if args.output else results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fmt = args.format

    # Load data
    pl.read_csv(str(results_dir / "raw_results.csv"))
    summary = pl.read_csv(str(results_dir / "summary.csv"))
    h2h = pl.read_csv(str(results_dir / "head_to_head.csv"))
    robustness = pl.read_csv(str(results_dir / "robustness.csv"))

    logger.info("Loaded results from %s", results_dir)

    # --- Figure 2: Head-to-Head ---
    baselines = h2h["baseline"].to_list()
    fig2 = plot_head_to_head(
        baselines,
        {
            "Sharpe": h2h["sharpe"].to_list(),
            "Sortino": h2h["sortino"].to_list(),
            "Win Rate": h2h["win_rate"].to_list(),
        },
    )
    save_figure(fig2, str(fig_dir / f"fig2_head_to_head.{fmt}"))

    # --- Figure 3: Robustness Gap ---
    fig3 = plot_robustness_gap(
        robustness["baseline"].to_list(),
        robustness["robustness_gap"].to_list(),
    )
    save_figure(fig3, str(fig_dir / f"fig3_robustness_gap.{fmt}"))

    # --- Figure 5: Radar Chart ---
    fig5 = plot_radar_chart(
        baselines[:5],  # top 5
        {
            "Sharpe": h2h["sharpe"].to_list()[:5],
            "Sortino": h2h["sortino"].to_list()[:5],
            "Win Rate": h2h["win_rate"].to_list()[:5],
            "1 - MaxDD": [1.0 - v for v in h2h["max_drawdown"].to_list()[:5]],
        },
    )
    save_figure(fig5, str(fig_dir / f"fig5_radar_chart.{fmt}"))

    # --- Figure 7: Stress Heatmap ---
    scenarios = summary.filter(pl.col("scenario") != "normal")["scenario"].unique().sort().to_list()
    baseline_list = summary["baseline"].unique().sort().to_list()

    sharpe_matrix = np.zeros((len(baseline_list), len(scenarios)))
    for i, bl in enumerate(baseline_list):
        for j, sc in enumerate(scenarios):
            row = summary.filter(
                (pl.col("baseline") == bl) & (pl.col("scenario") == sc)
            )
            if row.height > 0:
                sharpe_matrix[i, j] = row["sharpe_mean"][0]

    fig7 = plot_stress_heatmap(baseline_list, scenarios, sharpe_matrix)
    save_figure(fig7, str(fig_dir / f"fig7_stress_heatmap.{fmt}"))

    # --- Figure 1: Learning curves, averaged over training seeds ---
    if args.runs is not None:
        by_condition: dict[str, list[list[float]]] = {}
        for path in sorted(Path(args.runs).glob("*/history.csv")):
            condition = path.parent.name.split("-seed")[0]
            sharpe = pl.read_csv(path)["student_sharpe"].to_list()
            by_condition.setdefault(condition, []).append(sharpe)
        curves = {}
        for condition, runs in by_condition.items():
            length = min(len(run) for run in runs)
            curves[condition] = np.mean([run[:length] for run in runs], axis=0).tolist()
        fig1 = plot_learning_curves(
            curves, title="Training Sharpe (each condition in its own markets)"
        )
        save_figure(fig1, str(fig_dir / f"fig1_learning_curves.{fmt}"))

    logger.info("Saved figures to %s", fig_dir)


if __name__ == "__main__":
    main()
