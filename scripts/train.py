#!/usr/bin/env python3
"""Train the ATSM teacher-student system.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/mac.yaml --teacher none --seed 42
    python scripts/train.py --config configs/smoke.yaml  # quick test

Source: PLAN Part 14, Step 37
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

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
from atsm.training.checkpointing import find_latest_checkpoint, save_checkpoint
from atsm.training.outer_loop import train_outer_loop

logger = logging.getLogger(__name__)


def write_history(path: Path, history: dict[str, Any]) -> None:
    """Write per-iteration training metrics to CSV."""
    columns = [k for k, v in history.items() if isinstance(v, list) and v]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", *columns])
        rows = zip(*(history[k] for k in columns), strict=True)
        for i, row in enumerate(rows, start=1):
            writer.writerow([i, *(float(x) for x in row)])


def main() -> None:
    """Parse args and run training."""
    # Anchor wall-clock at process entry, BEFORE argparse / config load /
    # BC pretraining. Job 6738341 proved that anchoring inside
    # train_outer_loop is wrong: BC ate ~28m of the 1h50m SLURM slot,
    # leaving wall-check useless because SLURM kills fire before the
    # train_outer_loop-relative deadline is even close. Passing this
    # as wall_start keeps ATSM_WALL_LIMIT_SEC honest against the full
    # process lifetime.
    process_start = time.time()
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
        help="Checkpoint to resume from, or 'auto' for the latest checkpoint "
             "of this run (starts fresh if there is none)",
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
    parser.add_argument(
        "--teacher", type=str, default=None,
        choices=[t.value for t in TeacherType],
        help="Override the teacher type. All other settings stay identical, "
             "so conditions remain comparable",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override the random seed",
    )
    parser.add_argument(
        "--iterations", type=int, default=None,
        help="Override training.outer_iterations",
    )
    args = parser.parse_args()
    if args.gpu_env:
        parser.error(
            "the GPU market does not yet match the corrected CPU market "
            "(see docs/ZARATAN.md)"
        )

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Load config
    config = load_config(args.config)
    if args.iterations is not None:
        config.training.outer_iterations = args.iterations
    if args.teacher is not None:
        config.teacher.type = TeacherType(args.teacher)
        config.name = f"{config.name}-{args.teacher}"
    if args.seed is not None:
        config.seed = args.seed
        config.name = f"{config.name}-seed{args.seed}"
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
    if args.resume == "auto":
        if (ckpt_dir / "final.pt").exists():
            logger.info("%s is already complete, nothing to do", config.name)
            return
        latest = find_latest_checkpoint(ckpt_dir)
        args.resume = str(latest) if latest is not None else None

    # Build student network
    student_network = AssetTemporalTransformer.from_config(
        config.student, config.market.num_assets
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

    # Resume from checkpoint if specified. Raw-load so optimizer state
    # reaches the PPOAgent's own optimizer inside train_outer_loop (the
    # previous resume path dropped Adam moments into a throwaway optimizer).
    start_iteration = 0
    initial_state: dict[str, Any] | None = None
    resumed_wandb_id: str | None = None
    if args.resume:
        logger.info("Resuming from checkpoint: %s", args.resume)
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        student_network.load_state_dict(ckpt["student_state_dict"])
        if teacher_network is not None and "teacher_state_dict" in ckpt:
            teacher_network.load_state_dict(ckpt["teacher_state_dict"])
        if "numpy_rng_state" in ckpt:
            np.random.set_state(ckpt["numpy_rng_state"])
        # torch.random.set_rng_state requires a CPU uint8 (ByteTensor).
        # torch.save/torch.load with map_location=cuda can surface the
        # state as a non-byte or non-CPU tensor depending on PyTorch
        # version (job 6830745 crashed here with TypeError). Normalize
        # explicitly so chain resume never trips on this edge.
        if "torch_rng_state" in ckpt:
            rng_state = ckpt["torch_rng_state"]
            if isinstance(rng_state, torch.Tensor):
                rng_state = rng_state.cpu().to(torch.uint8)
            try:
                torch.random.set_rng_state(rng_state)
            except (TypeError, RuntimeError) as e:
                logger.warning(
                    "torch RNG restore failed (%s) — reseeding from config", e,
                )
                torch.manual_seed(config.seed)
        if torch.cuda.is_available() and "cuda_rng_state" in ckpt:
            try:
                cuda_state = ckpt["cuda_rng_state"]
                # Same coercion for per-device CUDA states (list of tensors).
                if isinstance(cuda_state, list):
                    cuda_state = [
                        s.cpu().to(torch.uint8) if isinstance(s, torch.Tensor) else s
                        for s in cuda_state
                    ]
                torch.cuda.set_rng_state_all(cuda_state)
            except (TypeError, RuntimeError) as e:
                logger.warning(
                    "cuda RNG restore failed (%s) — reseeding from config", e,
                )
                torch.cuda.manual_seed_all(config.seed)
        extra = ckpt.get("extra_state", {}) or {}
        start_iteration = int(extra.get("next_iteration", ckpt.get("iteration", 0)))
        resumed_wandb_id = extra.get("wandb_run_id")
        initial_state = {
            **extra,
            "student_optimizer_state_dict": ckpt.get("student_optimizer_state_dict"),
            "teacher_optimizer_state_dict": ckpt.get("teacher_optimizer_state_dict"),
        }
        logger.info("Resumed at iteration %d", start_iteration)

    # Imitation pre-training (behavioral cloning). Skipped on resume:
    # 1. Correctness — BC overwrites checkpoint's trained student
    #    weights with a fresh fit on expert data, discarding every
    #    outer-loop iter of prior learning. Bit-exact chain resume
    #    requires trained weights to persist untouched.
    # 2. Budget — job 6738341 showed BC consumes ~28 minutes of the
    #    1h50m SLURM walltime. Re-running on each chain link means
    #    the 80m wall_limit budget never covers enough outer iters to
    #    reach the periodic checkpoint cadence, breaking the chain.
    if config.student.imitation_pretrain and not args.resume:
        from atsm.envs.market_env import MultiAssetMarketEnv
        from atsm.training.imitation import (
            collect_expert_data,
            train_behavioral_cloning,
        )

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
                id=resumed_wandb_id,
                resume="allow" if resumed_wandb_id else None,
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

    # Wall-clock budget for SLURM chaining. Set via env so the sbatch
    # wrapper owns the policy; None → no limit (local dev).
    wall_env = os.environ.get("ATSM_WALL_LIMIT_SEC")
    wall_limit_sec = float(wall_env) if wall_env else None
    save_every_n = int(os.environ.get("ATSM_SAVE_EVERY_N", "50"))
    sentinel_path = ckpt_dir / "TRAINING_INCOMPLETE"

    # Snapshot both networks' optimizer state from the PPOAgents owned
    # inside train_outer_loop. We don't have handles here, so the callback
    # receives the live optimizer state dicts and the composed training
    # state bundle; it writes a single checkpoint_<iter>.pt via the same
    # save_checkpoint helper used for final.pt.
    def _save_callback(next_iter: int, state_bundle: dict[str, Any]) -> None:
        ckpt_path = ckpt_dir / f"checkpoint_{next_iter:06d}.pt"
        extra: dict[str, Any] = dict(state_bundle)
        if _wandb is not None and getattr(_wandb, "run", None) is not None:
            extra["wandb_run_id"] = _wandb.run.id
        # Resume reads student/teacher optimizer_state_dict at the top
        # level (matching save_checkpoint's layout). Load the live
        # PPOAgent Adam state into proxy optimizers whose param_groups
        # match the networks — save_checkpoint will then serialize it
        # at the expected top-level key.
        student_opt_state = extra.pop("__student_optimizer_state__", None)
        teacher_opt_state = extra.pop("__teacher_optimizer_state__", None)
        s_opt = torch.optim.Adam(student_network.parameters(), lr=config.ppo.lr)
        if student_opt_state is not None:
            s_opt.load_state_dict(student_opt_state)
        t_opt = None
        if teacher_network is not None and teacher_opt_state is not None:
            t_opt = torch.optim.Adam(teacher_network.parameters(), lr=config.teacher.lr)
            t_opt.load_state_dict(teacher_opt_state)
        save_checkpoint(
            path=ckpt_path,
            iteration=next_iter,
            student_network=student_network,
            student_optimizer=s_opt,
            teacher_network=teacher_network,
            teacher_optimizer=t_opt,
            history=extra.get("history", {}),
            config=config,
            extra_state=extra,
        )
        # Mark chain-incomplete. Only final.pt clears it.
        sentinel_path.write_text(str(next_iter))
        logger.info("Chained checkpoint written: %s", ckpt_path)

    # Train
    start = time.time()
    history = train_outer_loop(
        student_network=student_network,
        teacher_network=teacher_network,
        bo_teacher=bo_teacher,
        base_config=config.market,
        base_agents=config.agents,
        student_ppo_config=config.ppo,
        outer_iterations=config.training.outer_iterations,
        device=device,
        seed=config.seed,
        student_config=config.student,
        teacher_config=config.teacher,
        trained_zoo_networks=trained_zoo_networks,
        use_gpu_env=args.gpu_env,
        gpu_batch_size=args.gpu_batch_size,
        use_fixed_config=(config.teacher.type == TeacherType.NONE),
        log_callback=_log_callback,
        start_iteration=start_iteration,
        initial_state=initial_state,
        wall_limit_sec=wall_limit_sec,
        wall_start=process_start,
        save_every_n_iters=save_every_n,
        save_callback=_save_callback,
    )
    elapsed = time.time() - start

    completed = bool(history.get("_completed", False))
    last_iter = int(history.get("_last_iteration", 0))
    final_sharpe = float(
        np.mean(history["student_sharpe"][-100:]) if history["student_sharpe"] else 0.0
    )
    logger.info(
        "Training segment done in %.1f min | completed=%s | last_iter=%d | sharpe=%.3f",
        elapsed / 60, completed, last_iter, final_sharpe,
    )

    # Log final summary to W&B
    if _wandb is not None:
        _wandb.log({
            "final_sharpe": final_sharpe,
            "training_hours": elapsed / 3600,
            "last_iteration": last_iter,
            "segment_completed": completed,
        })
        if completed:
            _wandb.finish()

    if completed:
        dummy = torch.optim.Adam(student_network.parameters(), lr=config.ppo.lr)
        save_checkpoint(
            path=ckpt_dir / "final.pt",
            iteration=config.training.outer_iterations,
            student_network=student_network,
            student_optimizer=dummy,
            teacher_network=teacher_network,
            history={k: v for k, v in history.items() if not k.startswith("_")},
            config=config,
        )
        if sentinel_path.exists():
            sentinel_path.unlink()
        logger.info("Saved final checkpoint to %s", ckpt_dir / "final.pt")
        write_history(ckpt_dir / "history.csv", history)
    else:
        # H2 fix: refuse to resubmit if no forward progress. Without
        # this guard, a wall-limit-below-one-iter config would loop
        # forever consuming chain budget while every segment restarts
        # from the same start_iteration.
        if last_iter <= start_iteration:
            logger.error(
                "Segment made no forward progress (start=%d, last=%d). "
                "Not writing sentinel — chain halts. Investigate logs/"
                "util_*.log and wall_limit_sec vs single-iter duration.",
                start_iteration, last_iter,
            )
            sys.exit(2)
        if not sentinel_path.exists():
            sentinel_path.write_text(str(last_iter))
        logger.info(
            "Segment exited early at iter %d — sentinel %s written",
            last_iter, sentinel_path,
        )


if __name__ == "__main__":
    main()
