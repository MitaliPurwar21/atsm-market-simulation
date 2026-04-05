"""Gymnasium wrappers for observation normalization and logging.

Provides:
- NormalizeObservation: Running mean/std normalization (Welford's algorithm)
- ClipObservation: Clip normalized observations to [-clip, clip]
- LoggingWrapper: W&B-compatible step logging

Source: PLAN Part 14, Step 15
"""

from __future__ import annotations

import logging
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class RunningMeanStd:
    """Welford's online algorithm for running mean and variance.

    Tracks mean and variance incrementally without storing all observations.
    Used for observation normalization in RL training.

    Attributes:
        mean: Running mean, shape (dim,).
        var: Running variance, shape (dim,).
        count: Number of observations seen.
    """

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-8) -> None:
        """Initialize running statistics.

        Args:
            shape: Shape of observations (e.g., (769,)).
            epsilon: Small value added to variance for numerical stability.
        """
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count: float = epsilon  # start with epsilon to avoid div-by-zero

    def update(self, batch: NDArray[np.float64]) -> None:
        """Update running statistics with a batch of observations.

        Uses Welford's parallel algorithm for numerical stability.

        Args:
            batch: Array of shape (batch_size, *shape) or (*shape,) for single obs.
        """
        if batch.ndim == 1:
            batch = batch.reshape(1, -1)

        batch_mean = np.mean(batch, axis=0)
        batch_var = np.var(batch, axis=0)
        batch_count = float(batch.shape[0])

        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self,
        batch_mean: NDArray[np.float64],
        batch_var: NDArray[np.float64],
        batch_count: float,
    ) -> None:
        """Update from pre-computed batch moments (Welford's parallel).

        Args:
            batch_mean: Mean of the batch.
            batch_var: Variance of the batch.
            batch_count: Number of observations in the batch.
        """
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total_count

        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, obs: NDArray[np.float64]) -> NDArray[np.float64]:
        """Normalize an observation using running statistics.

        Args:
            obs: Raw observation.

        Returns:
            Normalized observation: (obs - mean) / sqrt(var).
        """
        return (obs - self.mean) / np.sqrt(self.var + 1e-8)


class NormalizeObservation(gym.ObservationWrapper):  # type: ignore[type-arg]
    """Wrapper that normalizes observations using running mean/std.

    Maintains running statistics of observations and normalizes each
    observation to approximately zero mean and unit variance. This is
    critical for stable RL training — raw observations can have wildly
    different scales (prices ~100, volumes ~1000, returns ~0.001).

    Can be frozen during evaluation to use training statistics.

    Attributes:
        rms: Running mean/std tracker.
        training: Whether to update statistics (True during training).
        clip: Maximum absolute value after normalization.
    """

    def __init__(
        self,
        env: gym.Env,  # type: ignore[type-arg]
        clip: float = 10.0,
        epsilon: float = 1e-8,
    ) -> None:
        """Initialize the normalization wrapper.

        Args:
            env: The environment to wrap.
            clip: Clip normalized observations to [-clip, clip].
            epsilon: Numerical stability constant.
        """
        super().__init__(env)
        obs_shape = self.observation_space.shape
        assert obs_shape is not None, "observation_space must have a shape"
        self.rms = RunningMeanStd(shape=obs_shape, epsilon=epsilon)
        self.training = True
        self.clip = clip

    def observation(self, observation: NDArray[np.float64]) -> NDArray[np.float64]:
        """Normalize a single observation.

        Args:
            observation: Raw observation from the environment.

        Returns:
            Normalized (and optionally clipped) observation.
        """
        if self.training:
            self.rms.update(observation)
        normalized = self.rms.normalize(observation)
        return np.clip(normalized, -self.clip, self.clip)

    def freeze(self) -> None:
        """Freeze statistics — stop updating during evaluation."""
        self.training = False

    def unfreeze(self) -> None:
        """Unfreeze statistics — resume updating during training."""
        self.training = True


class ClipReward(gym.RewardWrapper):  # type: ignore[type-arg]
    """Wrapper that clips rewards to a fixed range.

    Prevents extreme reward values from destabilizing training.

    Attributes:
        clip: Maximum absolute reward value.
    """

    def __init__(
        self,
        env: gym.Env,  # type: ignore[type-arg]
        clip: float = 10.0,
    ) -> None:
        """Initialize the reward clipper.

        Args:
            env: The environment to wrap.
            clip: Maximum absolute reward value.
        """
        super().__init__(env)
        self.clip = clip

    def reward(self, reward: Any) -> float:  # type: ignore[override]
        """Clip the reward.

        Args:
            reward: Raw reward from the environment.

        Returns:
            Clipped reward in [-clip, clip].
        """
        return float(np.clip(float(reward), -self.clip, self.clip))


class LoggingWrapper(gym.Wrapper):  # type: ignore[type-arg]
    """Wrapper that logs episode statistics.

    Tracks per-episode cumulative reward, length, and portfolio value.
    Compatible with W&B logging — stores metrics in info dict.

    Attributes:
        episode_reward: Cumulative reward for current episode.
        episode_length: Steps in current episode.
    """

    def __init__(self, env: gym.Env) -> None:  # type: ignore[type-arg]
        """Initialize the logging wrapper.

        Args:
            env: The environment to wrap.
        """
        super().__init__(env)
        self.episode_reward: float = 0.0
        self.episode_length: int = 0
        self._episode_count: int = 0

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Reset and clear episode counters.

        Args:
            seed: Optional seed.
            options: Optional reset options.

        Returns:
            Tuple of (observation, info).
        """
        self.episode_reward = 0.0
        self.episode_length = 0
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, info

    def step(
        self, action: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        """Step and accumulate episode statistics.

        Args:
            action: Agent action.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        obs, raw_reward, terminated, truncated, info = self.env.step(action)
        reward = float(raw_reward)

        self.episode_reward += reward
        self.episode_length += 1

        if terminated or truncated:
            self._episode_count += 1
            info["episode"] = {
                "r": self.episode_reward,
                "l": self.episode_length,
                "count": self._episode_count,
            }
            logger.info(
                "Episode %d: reward=%.4f, length=%d",
                self._episode_count,
                self.episode_reward,
                self.episode_length,
            )

        return np.asarray(obs, dtype=np.float64), reward, terminated, truncated, info
