#!/usr/bin/env python3
"""Compare trained students and baselines on identical held-out markets.

Every strategy trades the normal market of the experiment config and nine
stress scenarios, with evaluation seeds that were not used for training.

Usage:
    python scripts/evaluate.py --config configs/mac.yaml --checkpoints checkpoints
    python scripts/evaluate.py --config configs/mac.yaml   # baselines only
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atsm.configs.loader import load_config
from atsm.evaluation.baselines import TrainedStudent, get_all_baselines
from atsm.evaluation.runner import (
    build_head_to_head_table,
    build_robustness_table,
    build_summary_table,
    compare_conditions,
    evaluate_strategies,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the evaluation and write the result tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=str, required=True,
        help="Experiment config: defines the normal market and evaluation seeds",
    )
    parser.add_argument(
        "--checkpoints", type=str, default=None,
        help="Directory with training runs. Every */final.pt in it is evaluated",
    )
    parser.add_argument(
        "--output", type=str, default="results",
        help="Output directory",
    )
    parser.add_argument(
        "--num-steps", type=int, default=1000,
        help="Steps per evaluation episode",
    )
    parser.add_argument(
        "--num-seeds", type=int, default=None,
        help="Use only the first N evaluation seeds",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel processes",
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
    # These log every simulated episode and every unfilled market order.
    logging.getLogger("atsm.core.registry").setLevel(logging.WARNING)
    logging.getLogger("atsm.envs.orderbook").setLevel(logging.ERROR)

    config = load_config(args.config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    strategies = get_all_baselines(config.market.num_assets, config.seed)
    if args.checkpoints is not None:
        paths = sorted(Path(args.checkpoints).glob("*/final.pt"))
        if not paths:
            parser.error(f"no */final.pt found in {args.checkpoints}")
        for path in paths:
            logger.info("Loading %s", path)
            strategies.append(TrainedStudent.from_checkpoint(path))

    results = evaluate_strategies(
        strategies,
        seeds=config.evaluation.seeds[: args.num_seeds],
        num_steps=args.num_steps,
        normal_market=config.market,
        normal_agents=config.agents,
        workers=args.workers,
    )
    head_to_head = build_head_to_head_table(results)
    robustness = build_robustness_table(results)
    comparison = compare_conditions(results)

    results.write_csv(output_dir / "raw_results.csv")
    build_summary_table(results).write_csv(output_dir / "summary.csv")
    head_to_head.write_csv(output_dir / "head_to_head.csv")
    robustness.write_csv(output_dir / "robustness.csv")
    comparison.write_csv(output_dir / "comparison.csv")

    with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=40, tbl_width_chars=160):
        print("\nNormal market")
        print(head_to_head)
        print("\nNormal vs. stress")
        print(robustness)
        if comparison.height:
            print("\nTeacher comparison, paired by training seed")
            print(comparison)
    logger.info("Results written to %s", output_dir)


if __name__ == "__main__":
    main()
