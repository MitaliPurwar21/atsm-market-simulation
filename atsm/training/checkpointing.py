"""Checkpoint management: save/load full training state.

Saves and restores everything needed for exact resumption:
    - Student and teacher network weights
    - Optimizer states (Adam moments)
    - RNG states (numpy + torch + CUDA)
    - Training iteration counter
    - Training history
    - DSR EMA state
    - Config for reproducibility verification

Source: PLAN Part 8, lines 720-724
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def save_checkpoint(
    path: str | Path,
    iteration: int,
    student_network: torch.nn.Module,
    student_optimizer: torch.optim.Optimizer,
    teacher_network: torch.nn.Module | None = None,
    teacher_optimizer: torch.optim.Optimizer | None = None,
    history: dict[str, list[float]] | None = None,
    config: Any = None,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Save a full training checkpoint.

    Includes all state needed for exact resumption: weights, optimizer
    moments, RNG states, iteration counter, and training history.

    Args:
        path: Output file path.
        iteration: Current outer loop iteration number.
        student_network: Student network module.
        student_optimizer: Student Adam optimizer.
        teacher_network: Teacher network (None if no teacher).
        teacher_optimizer: Teacher Adam optimizer (None if no teacher).
        history: Training history dict.
        config: Experiment config for verification on resume.
        extra_state: Additional state to save (DSR state, etc.).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "iteration": iteration,
        "student_state_dict": student_network.state_dict(),
        "student_optimizer_state_dict": student_optimizer.state_dict(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.random.get_rng_state(),
        "history": history or {},
        "config": config,
    }

    if teacher_network is not None:
        checkpoint["teacher_state_dict"] = teacher_network.state_dict()
    if teacher_optimizer is not None:
        checkpoint["teacher_optimizer_state_dict"] = teacher_optimizer.state_dict()

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    if extra_state:
        checkpoint["extra_state"] = extra_state

    # Write to a temporary file first so an interrupted save (job time limit,
    # power loss) cannot leave a truncated checkpoint behind.
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)
    logger.info("Saved checkpoint at iteration %d to %s", iteration, path)


def load_checkpoint(
    path: str | Path,
    student_network: torch.nn.Module,
    student_optimizer: torch.optim.Optimizer,
    teacher_network: torch.nn.Module | None = None,
    teacher_optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load a full training checkpoint and restore all state.

    Restores network weights, optimizer moments, and RNG states so
    training can resume exactly where it left off.

    Args:
        path: Checkpoint file path.
        student_network: Student network to load weights into.
        student_optimizer: Student optimizer to load state into.
        teacher_network: Teacher network (None to skip).
        teacher_optimizer: Teacher optimizer (None to skip).
        device: Device to map tensors to.

    Returns:
        Dict with keys: iteration, history, config, extra_state.

    Raises:
        FileNotFoundError: If checkpoint file doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    if device is None:
        device = torch.device("cpu")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Restore networks
    student_network.load_state_dict(checkpoint["student_state_dict"])
    student_optimizer.load_state_dict(checkpoint["student_optimizer_state_dict"])

    if teacher_network is not None and "teacher_state_dict" in checkpoint:
        teacher_network.load_state_dict(checkpoint["teacher_state_dict"])
    if teacher_optimizer is not None and "teacher_optimizer_state_dict" in checkpoint:
        teacher_optimizer.load_state_dict(checkpoint["teacher_optimizer_state_dict"])

    # Restore RNG states
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.random.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    logger.info(
        "Loaded checkpoint from %s (iteration %d)",
        path, checkpoint.get("iteration", -1),
    )

    return {
        "iteration": checkpoint.get("iteration", 0),
        "history": checkpoint.get("history", {}),
        "config": checkpoint.get("config"),
        "extra_state": checkpoint.get("extra_state", {}),
    }


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Find the most recent checkpoint file in a directory.

    Looks for files matching 'checkpoint_*.pt' and returns the one
    with the highest iteration number.

    Args:
        checkpoint_dir: Directory to search.

    Returns:
        Path to the latest checkpoint, or None if none found.
    """
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None

    def _parse_iter(p: Path) -> int:
        try:
            return int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            return -1

    checkpoints = sorted(ckpt_dir.glob("checkpoint_*.pt"), key=_parse_iter)
    if not checkpoints:
        # Also check for final.pt
        final = ckpt_dir / "final.pt"
        return final if final.exists() else None

    return checkpoints[-1]
