#!/usr/bin/env python3
"""Evaluate trained models against baselines across stress scenarios.

Usage:
    python scripts/evaluate.py --config configs/hpc_full.yaml
    python scripts/evaluate.py --config configs/default.yaml --output results/
    python scripts/evaluate.py --config configs/smoke.yaml --no-bayesian

Source: PLAN Part 14, Step 37
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atsm.configs.loader import load_config
from atsm.evaluation.baselines import get_all_baselines
from atsm.evaluation.runner import (
    build_head_to_head_table,
    build_robustness_table,
    build_summary_table,
    evaluate_all_baselines,
)
from atsm.evaluation.statistical import compare_groups, format_comparison
from atsm.evaluation.stress import get_all_stress_scenarios

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse args and run evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Evaluate ATSM baselines")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--output", type=str, default="results",
        help="Output directory for results tables",
    )
    parser.add_argument(
        "--num-steps", type=int, default=1000,
        help="Steps per synthetic evaluation episode",
    )
    parser.add_argument(
        "--no-bayesian", action="store_true",
        help="Skip Bayesian comparison (faster)",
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

    config = load_config(args.config)
    output_dir = Path(args.output) / config.name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get baselines and scenarios
    baselines = get_all_baselines(num_assets=config.market.num_assets, seed=config.seed)
    scenarios = get_all_stress_scenarios()
    seeds = config.evaluation.seeds

    logger.info(
        "Evaluating %d baselines x %d scenarios x %d seeds",
        len(baselines), len(scenarios) + 1, len(seeds),
    )

    # Run full evaluation
    results = evaluate_all_baselines(
        baselines=baselines,
        scenarios=scenarios,
        seeds=seeds,
        num_steps=args.num_steps,
    )

    # Build tables
    summary = build_summary_table(results)
    robustness = build_robustness_table(results)
    h2h = build_head_to_head_table(results)

    # Save CSVs
    results.write_csv(str(output_dir / "raw_results.csv"))
    summary.write_csv(str(output_dir / "summary.csv"))
    robustness.write_csv(str(output_dir / "robustness.csv"))
    h2h.write_csv(str(output_dir / "head_to_head.csv"))

    logger.info("Saved results to %s", output_dir)

    # Print summary
    with pl.Config(tbl_rows=50, tbl_cols=-1):
        print("\n=== HEAD-TO-HEAD (Normal) ===")
        print(h2h)
        print("\n=== ROBUSTNESS GAP ===")
        print(robustness)

    # Statistical comparison: top baseline vs EqualWeight
    normal_results = results.filter(pl.col("scenario") == "normal")
    baseline_names = normal_results["baseline"].unique().to_list()

    if len(baseline_names) >= 2:
        # Compare first baseline against EqualWeight
        target = baseline_names[0]
        reference = "EqualWeight"
        if reference in baseline_names:
            a = normal_results.filter(pl.col("baseline") == target)["sharpe"].to_numpy()
            b = normal_results.filter(pl.col("baseline") == reference)["sharpe"].to_numpy()

            if len(a) == len(b) and len(a) >= 2:
                comp = compare_groups(
                    a, b,
                    group_a_name=target,
                    group_b_name=reference,
                    metric_name="sharpe",
                    run_bayesian=not args.no_bayesian,
                )
                print(f"\n=== STATISTICAL COMPARISON ===")
                print(format_comparison(comp))

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
