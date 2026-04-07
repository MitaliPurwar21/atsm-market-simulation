#!/usr/bin/env python3
"""Train zoo agents to RL v2 using the existing zoo training infrastructure.

Usage:
    python scripts/train_zoo.py --config configs/hpc_full.yaml --output-dir zoo_checkpoints/
    python scripts/train_zoo.py --config configs/smoke.yaml --output-dir zoo_checkpoints/  # quick test
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atsm.configs.loader import load_config
from atsm.training.zoo_training import train_all_zoo_agents, save_zoo_checkpoints

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse args and train all RL-eligible zoo agents."""
    parser = argparse.ArgumentParser(description="Train zoo agents to RL v2")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--output-dir", type=str, default="zoo_checkpoints",
                        help="Directory for saving zoo checkpoints")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: 'cuda', 'cpu', or 'auto' (default)")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config = load_config(args.config)

    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    logger.info(
        "Training zoo agents (seed=%d, device=%s, steps=%d)",
        config.seed, device, config.training.zoo_training_steps,
    )

    # Train all RL-eligible zoo agents using the existing infrastructure
    output_path = Path(args.output_dir) / config.name
    trained_networks = train_all_zoo_agents(
        agent_configs=config.agents,
        total_steps=config.training.zoo_training_steps,
        max_steps=config.training.zoo_max_steps,
        eval_interval=config.training.zoo_eval_interval,
        eval_window=config.training.zoo_eval_window,
        device=device,
        seed=config.seed,
        checkpoint_dir=output_path,
    )

    # Final save (redundant but explicit)
    save_zoo_checkpoints(trained_networks, output_path)
    logger.info("Saved %d zoo checkpoints to %s", len(trained_networks), output_path)


if __name__ == "__main__":
    main()
