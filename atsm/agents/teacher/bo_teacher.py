"""Bayesian Optimization teacher using BoTorch.

Uses a Gaussian Process with Matern 5/2 kernel as surrogate model,
and Expected Improvement (EI) as the acquisition function.

Procedure: 50 random initial configs, then iterate:
    fit GP -> optimize EI -> evaluate config -> add observation

Source: PLAN Part 6, lines 621-628
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.core.constants import (
    AGGRESSIVENESS_MAX,
    AGGRESSIVENESS_MIN,
    FEE_RATE_MAX,
    FEE_RATE_MIN,
    SHOCK_MAGNITUDE_MAX,
    SHOCK_MAGNITUDE_MIN,
    VOLATILITY_SCALE_MAX,
    VOLATILITY_SCALE_MIN,
)
from atsm.core.types import TEACHER_CONTINUOUS_DIM, TEACHER_DISCRETE_DIMS

logger = logging.getLogger(__name__)

# Total dimensions for BO: all 27 treated as continuous
_BO_DIM: int = len(TEACHER_DISCRETE_DIMS) + TEACHER_CONTINUOUS_DIM  # 27


class BOTeacher:
    """Bayesian Optimization teacher using BoTorch.

    Treats all 27 teacher action dimensions as continuous for BO
    (discrete actions are rounded after optimization). Uses Expected
    Improvement with a diversity penalty.

    Attributes:
        initial_random_configs: Number of random configs before BO starts.
        train_X: Observed config vectors, shape (N, 27).
        train_Y: Observed rewards, shape (N, 1).
    """

    def __init__(
        self,
        initial_random_configs: int = 50,
        seed: int = 42,
    ) -> None:
        """Initialize the BO teacher.

        Args:
            initial_random_configs: Number of random configs to collect
                before fitting the GP.
            seed: Random seed.
        """
        self.initial_random_configs = initial_random_configs
        self.rng = np.random.default_rng(seed)

        # Bounds for all 27 dims in [0, 1] (normalized space)
        self._bounds = torch.tensor(
            [[0.0] * _BO_DIM, [1.0] * _BO_DIM],
            dtype=torch.float64,
        )

        # Observed data
        self.train_X: list[NDArray[np.float64]] = []
        self.train_Y: list[float] = []
        self._iteration: int = 0

    def suggest(self) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Suggest the next market configuration to evaluate.

        During the initial phase, returns random configs.
        After that, fits a GP and optimizes Expected Improvement.

        Returns:
            Tuple of (discrete_actions, continuous_actions):
                discrete_actions: shape (8,) integer array.
                continuous_actions: shape (19,) float array in [-1, 1].
        """
        self._iteration += 1

        if self._iteration <= self.initial_random_configs:
            return self._random_config()

        return self._bo_suggest()

    def observe(self, config_vector: NDArray[np.float64], reward: float) -> None:
        """Record an observation (config, reward) for GP fitting.

        Args:
            config_vector: 27-dim config that was evaluated.
            reward: Teacher reward received.
        """
        self.train_X.append(config_vector.copy())
        self.train_Y.append(reward)

    def _random_config(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Generate a random valid config.

        Returns:
            Tuple of (discrete_actions, continuous_actions).
        """
        # Random discrete actions within valid ranges
        discrete = np.array(
            [self.rng.integers(0, K) for K in TEACHER_DISCRETE_DIMS],
            dtype=np.int64,
        )

        # Random continuous actions in [-1, 1]
        continuous = self.rng.uniform(-1.0, 1.0, size=TEACHER_CONTINUOUS_DIM).astype(
            np.float64
        )

        return discrete, continuous

    def _bo_suggest(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Use BoTorch to suggest the next config via Expected Improvement.

        Fits a GP to observed (config, reward) data, then optimizes EI
        to find the most promising config.

        Returns:
            Tuple of (discrete_actions, continuous_actions).
        """
        try:
            from botorch.acquisition import ExpectedImprovement
            from botorch.fit import fit_gpytorch_mll
            from botorch.models import SingleTaskGP
            from botorch.optim import optimize_acqf
            from gpytorch.mlls import ExactMarginalLogLikelihood
        except ImportError:
            logger.warning("BoTorch not available, falling back to random config")
            return self._random_config()

        # Normalize data to [0, 1] for GP
        X = torch.tensor(np.array(self.train_X), dtype=torch.float64)
        Y = torch.tensor(self.train_Y, dtype=torch.float64).unsqueeze(-1)

        # Normalize X to [0, 1]
        X_min = X.min(dim=0).values
        X_max = X.max(dim=0).values
        X_range = X_max - X_min
        X_range = torch.where(X_range > 1e-8, X_range, torch.ones_like(X_range))
        X_norm = (X - X_min) / X_range

        # Standardize Y
        Y_mean = Y.mean()
        Y_std = Y.std()
        if Y_std < 1e-8:
            Y_std = torch.tensor(1.0, dtype=torch.float64)
        Y_norm = (Y - Y_mean) / Y_std

        # Fit GP
        model = SingleTaskGP(X_norm, Y_norm)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        try:
            fit_gpytorch_mll(mll)
        except Exception as e:
            logger.warning("GP fitting failed: %s. Using random config.", e)
            return self._random_config()

        # Optimize Expected Improvement
        best_f = Y_norm.max().item()
        ei = ExpectedImprovement(model=model, best_f=best_f)

        try:
            candidate, _ = optimize_acqf(
                acq_function=ei,
                bounds=self._bounds.to(dtype=torch.float64),
                q=1,
                num_restarts=5,
                raw_samples=512,
            )
        except Exception as e:
            logger.warning("EI optimization failed: %s. Using random config.", e)
            return self._random_config()

        # Unnormalize candidate back to original space
        x = (candidate.squeeze(0) * X_range + X_min).numpy()

        # Split into discrete and continuous
        n_discrete = len(TEACHER_DISCRETE_DIMS)
        discrete_raw = x[:n_discrete]
        continuous_raw = x[n_discrete:]

        # Round discrete actions and clamp to valid ranges
        discrete = np.array(
            [
                int(np.clip(np.round(discrete_raw[i]), 0, K - 1))
                for i, K in enumerate(TEACHER_DISCRETE_DIMS)
            ],
            dtype=np.int64,
        )

        # Clamp continuous to [-1, 1]
        continuous = np.clip(continuous_raw, -1.0, 1.0).astype(np.float64)

        return discrete, continuous

    def reset(self) -> None:
        """Reset for a new training run."""
        self.train_X.clear()
        self.train_Y.clear()
        self._iteration = 0
