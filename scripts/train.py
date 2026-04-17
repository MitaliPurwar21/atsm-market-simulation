#!/usr/bin/env python3
"""Train the ATSM teacher-student system.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/hpc_full.yaml --device cuda
    python scripts/train.py --config configs/smoke.yaml  # quick test

Source: PLAN Part 14, Step 37
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import atsm.agents.zoo  # noqa: F401 — triggers agent registration
from atsm.agents.student.transformer import AssetTemporalTransformer
from atsm.agents.teacher.bo_teacher import BOTeacher
from atsm.agents.teacher.ppo_teacher import PPOTeacherNetwork
from atsm.configs.loader import load_config
from atsm.core.types import TeacherType
from atsm.training.outer_loop import train_outer_loop

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse args and run training."""
    parser = argparse.ArgumentParser(description="Train ATSM teacher-student system")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: 'cuda', 'cpu', or 'auto' (default)",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints",
        help="Directory for saving checkpoints",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--zoo-checkpoints", type=str, default=None,
        help="Path to directory with trained zoo .pt files",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument(
        "--gpu-env", action="store_true",
        help="Use GPU-vectorized market env (VectorizedMarketEnv) for training",
    )
    parser.add_argument(
        "--gpu-batch-size", type=int, default=2048,
        help="Number of parallel envs for GPU market env (default: 2048)",
    )
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Load config
    config = load_config(args.config)
    logger.info("Experiment: %s (seed=%d)", config.name, config.seed)

    # Set seeds
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.deterministic = True

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info("Using device: %s", device)

    # Create checkpoint dir
    ckpt_dir = Path(args.checkpoint_dir) / config.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Build student network
    dim_ff = config.student.dim_ff or (config.student.hidden_dim * 4)
    student_network = AssetTemporalTransformer(
        num_assets=config.market.num_assets,
        d_model=config.student.hidden_dim,
        n_layers=config.student.num_layers,
        n_heads=config.student.num_heads,
        dim_ff=dim_ff,
        lstm_hidden=config.student.lstm_hidden,
        dropout=config.student.dropout,
    ).to(device)

    param_count = sum(p.numel() for p in student_network.parameters())
    logger.info("Student network: %d parameters", param_count)

    # Build teacher network
    teacher_network = None
    bo_teacher = None
    if config.teacher.type == TeacherType.PPO:
        teacher_network = PPOTeacherNetwork(
            obs_dim=200,
            hidden_dim=256,
            continuous_dim=19,
        ).to(device)
        t_params = sum(p.numel() for p in teacher_network.parameters())
        logger.info("Teacher network: %d parameters", t_params)
    elif config.teacher.type == TeacherType.BAYESIAN:
        bo_teacher = BOTeacher(
            initial_random_configs=config.teacher.initial_random_configs,
            seed=config.seed,
        )
        logger.info(
            "Using Bayesian Optimization teacher (initial_random=%d)",
            config.teacher.initial_random_configs,
        )
    elif config.teacher.type == TeacherType.RANDOM:
        logger.info("Using random teacher (no network)")
    else:
        logger.info("No teacher — fixed market config")

    # Resume from checkpoint if specified
    if args.resume:
        from atsm.training.checkpointing import load_checkpoint
        logger.info("Resuming from checkpoint: %s", args.resume)
        # Create a temporary optimizer for loading state
        student_optimizer = torch.optim.Adam(student_network.parameters(), lr=config.ppo.lr)
        teacher_optimizer = (
            torch.optim.Adam(teacher_network.parameters(), lr=config.teacher.lr)
            if teacher_network else None
        )
        ckpt_data = load_checkpoint(
            args.resume, student_network, student_optimizer,
            teacher_network, teacher_optimizer, device,
        )
        logger.info("Resumed from iteration %d", ckpt_data["iteration"])

    # Imitation pre-training (behavioral cloning)
    if config.student.imitation_pretrain:
        from atsm.training.imitation import collect_expert_data, train_behavioral_cloning
        from atsm.envs.market_env import MultiAssetMarketEnv

        logger.info("Running imitation pre-training (behavioral cloning)")
        bc_env = MultiAssetMarketEnv(
            config=config.market,
            agent_configs=config.agents,
            seed=config.seed,
        )
        obs_data, expert_data = collect_expert_data(
            bc_env, num_episodes=100, seed=config.seed,
        )
        bc_history = train_behavioral_cloning(
            network=student_network,
            observations=obs_data,
            expert_weights=expert_data,
            lr=config.student.imitation_lr,
            batch_size=config.student.imitation_batch_size,
            epochs=config.student.imitation_epochs,
            device=device,
        )
        logger.info(
            "BC pre-training complete: %d epochs, final val_loss=%.6f",
            len(bc_history),
            bc_history[-1]["val_loss"] if bc_history else float("nan"),
        )

    # Initialize W&B (optional — only if wandb is installed and project is set)
    try:
        import wandb as _wandb
    except ImportError:
        _wandb = None

    if _wandb is not None and config.wandb_project:
        try:
            _wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity or None,
                name=config.name,
                tags=config.tags,
                config={
                    "seed": config.seed,
                    "market": vars(config.market) if hasattr(config.market, '__dict__') else str(config.market),
                    "student": vars(config.student) if hasattr(config.student, '__dict__') else str(config.student),
                    "teacher_type": config.teacher.type.value,
                    "outer_iterations": config.training.outer_iterations,
                },
            )
            logger.info("W&B initialized: project=%s", config.wandb_project)
        except Exception as e:
            logger.warning("W&B init failed (%s) — continuing without experiment tracking", e)
            _wandb = None
    else:
        _wandb = None
        if config.wandb_project:
            logger.warning("wandb not installed — skipping experiment tracking")

    def _log_callback(metrics: dict) -> None:
        # Guard: a transient W&B failure (network blip, rate limit, schema drift)
        # must NOT kill a multi-day HPC run. Log + swallow.
        if _wandb is not None:
            try:
                _wandb.log(metrics)
            except Exception as e:  # noqa: BLE001 — intentional broad catch
                logger.warning("W&B log failed (iter metrics dropped): %s", e)

    # Load trained zoo networks if available
    trained_zoo_networks = None
    if args.zoo_checkpoints:
        from atsm.training.zoo_training import load_zoo_checkpoints
        trained_zoo_networks = load_zoo_checkpoints(args.zoo_checkpoints, device)
        logger.info(
            "Loaded %d trained zoo networks from %s",
            len(trained_zoo_networks), args.zoo_checkpoints,
        )

    # Train
    start = time.time()
    history = train_outer_loop(
        student_network=student_network,
        teacher_network=teacher_network,
        bo_teacher=bo_teacher,
        base_config=config.market,
        student_ppo_config=config.ppo,
        outer_iterations=config.training.outer_iterations,
        device=device,
        seed=config.seed,
        student_config=config.student,
        teacher_config=config.teacher,
        trained_zoo_networks=trained_zoo_networks,
        use_gpu_env=args.gpu_env,
        gpu_batch_size=args.gpu_batch_size,
        log_callback=_log_callback,
    )
    elapsed = time.time() - start

    final_sharpe = float(
        np.mean(history["student_sharpe"][-100:]) if history["student_sharpe"] else 0.0
    )
    logger.info(
        "Training complete in %.1f hours. Final Sharpe (last 100): %.3f",
        elapsed / 3600, final_sharpe,
    )

    # Log final summary to W&B
    if _wandb is not None:
        _wandb.log({
            "final_sharpe": final_sharpe,
            "training_hours": elapsed / 3600,
            "total_iterations": config.training.outer_iterations,
        })
        _wandb.finish()

    # Save final checkpoint with full state
    from atsm.training.checkpointing import save_checkpoint
    student_optimizer = torch.optim.Adam(student_network.parameters(), lr=config.ppo.lr)
    save_checkpoint(
        path=ckpt_dir / "final.pt",
        iteration=config.training.outer_iterations,
        student_network=student_network,
        student_optimizer=student_optimizer,
        teacher_network=teacher_network,
        history=history,
        config=config,
    )
    logger.info("Saved final checkpoint to %s", ckpt_dir / "final.pt")


if __name__ == "__main__":
    main()
