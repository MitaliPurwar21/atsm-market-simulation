"""Weights & Biases logging integration for ATSM training.

Provides a thin wrapper around wandb that gracefully degrades when
wandb is not installed or not configured. Logs per-iteration and
per-episode metrics for experiment tracking.

Usage:
    logger = WandbLogger(config)
    logger.log_iteration(iteration, metrics_dict)
    logger.finish()

Source: PLAN Part 9 — Tech Stack
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class WandbLogger:
    """W&B experiment logger with graceful fallback.

    When wandb is not installed or initialization fails, all log calls
    become no-ops. This allows the same training code to run with or
    without W&B.

    Attributes:
        enabled: Whether wandb is active.
        run: The wandb run object (None if disabled).
    """

    def __init__(
        self,
        project: str = "atsm",
        name: str = "atsm-default",
        entity: str = "",
        tags: list[str] | None = None,
        config: Any = None,
        enabled: bool = True,
    ) -> None:
        """Initialize W&B logging.

        Args:
            project: W&B project name.
            name: Run name.
            entity: W&B entity (user or team). Empty = default.
            tags: Run tags for filtering.
            config: Experiment config to log as hyperparameters.
            enabled: If False, skip initialization entirely.
        """
        self.enabled = False
        self.run = None

        if not enabled:
            logger.info("W&B logging disabled by config")
            return

        try:
            import wandb

            init_kwargs: dict[str, Any] = {
                "project": project,
                "name": name,
                "tags": tags or [],
                "config": config,
            }
            if entity:
                init_kwargs["entity"] = entity

            self.run = wandb.init(**init_kwargs)
            self.enabled = True
            logger.info("W&B initialized: project=%s, run=%s", project, name)
        except ImportError:
            logger.warning("wandb not installed — logging disabled")
        except Exception as e:
            logger.warning("wandb init failed (%s) — logging disabled", e)

    def log_iteration(
        self,
        iteration: int,
        metrics: dict[str, float],
    ) -> None:
        """Log metrics for one outer loop iteration.

        Args:
            iteration: Current iteration number.
            metrics: Dict of metric name -> value.
        """
        if not self.enabled:
            return

        import wandb
        wandb.log({"iteration": iteration, **metrics}, step=iteration)

    def log_episode(
        self,
        episode: int,
        metrics: dict[str, float],
    ) -> None:
        """Log metrics for one student episode.

        Args:
            episode: Episode number.
            metrics: Dict of metric name -> value.
        """
        if not self.enabled:
            return

        import wandb
        wandb.log({"episode": episode, **metrics})

    def log_summary(self, summary: dict[str, float]) -> None:
        """Log summary metrics at the end of training.

        Args:
            summary: Dict of summary metric name -> value.
        """
        if not self.enabled or self.run is None:
            return

        for key, val in summary.items():
            self.run.summary[key] = val

    def finish(self) -> None:
        """Finish the W&B run."""
        if not self.enabled:
            return

        import wandb
        wandb.finish()
        logger.info("W&B run finished")
