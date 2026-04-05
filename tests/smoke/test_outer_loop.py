"""Tests for config validation, BO teacher, and outer loop.

Step 26 Gate: Invalid config in -> valid config out.
Step 27 Gate: BoTorch acquisition function runs.
Gate 9: 10 outer iterations complete.

Source: PLAN Part 14, Steps 26-28
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atsm.agents.student.transformer import AssetTemporalTransformer
from atsm.agents.teacher.bo_teacher import BOTeacher
from atsm.agents.teacher.config_validator import validate_teacher_config
from atsm.agents.teacher.ppo_teacher import PPOTeacherNetwork

# Import zoo agents to trigger @register_agent decorators
from atsm.agents.zoo import institutional  # noqa: F401
from atsm.agents.zoo import manipulator  # noqa: F401
from atsm.agents.zoo import market_maker  # noqa: F401
from atsm.agents.zoo import mean_reversion  # noqa: F401
from atsm.agents.zoo import momentum  # noqa: F401
from atsm.agents.zoo import noise  # noqa: F401
from atsm.core.types import MarketConfig
from atsm.training.outer_loop import train_outer_loop


class TestConfigValidation:
    """Step 26 Gate: Invalid config in -> valid config out."""

    def test_invalid_config_produces_valid(self) -> None:
        """Extreme/invalid raw actions should produce valid config."""
        # All max discrete values, all +1 continuous
        discrete = np.array([10, 10, 10, 5, 10, 3, 2, 5], dtype=np.int64)
        continuous = np.ones(19, dtype=np.float64)

        config, agents, vec = validate_teacher_config(discrete, continuous)

        assert config.num_assets == 5
        assert config.fee_rate >= 0.0001
        assert config.fee_rate <= 0.005
        assert len(agents) > 0
        total_agents = sum(a.count for a in agents)
        assert total_agents >= 3

    def test_zero_agents_enforces_minimum(self) -> None:
        """Zero agent counts should be corrected to minimum."""
        discrete = np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
        continuous = np.zeros(19, dtype=np.float64)

        config, agents, vec = validate_teacher_config(discrete, continuous)

        total_agents = sum(a.count for a in agents)
        assert total_agents >= 3
        # Should have at least 1 market maker
        mm_count = sum(a.count for a in agents if a.agent_type.value == "market_maker")
        assert mm_count >= 1

    def test_correlation_matrix_valid(self) -> None:
        """Output correlation matrix should be positive definite."""
        discrete = np.array([2, 2, 2, 1, 3, 1, 0, 0], dtype=np.int64)
        # Random correlations that might not be PSD
        continuous = np.random.randn(19).astype(np.float64)

        config, _, _ = validate_teacher_config(discrete, continuous)

        eigenvalues = np.linalg.eigvalsh(config.correlation_matrix)
        assert np.all(eigenvalues > 0), f"Not PSD: {eigenvalues}"

    def test_config_vector_is_27_dim(self) -> None:
        """Config vector should be 27 dimensions for diversity calculation."""
        discrete = np.array([2, 2, 2, 1, 3, 1, 0, 0], dtype=np.int64)
        continuous = np.zeros(19, dtype=np.float64)

        _, _, vec = validate_teacher_config(discrete, continuous)
        assert vec.shape == (27,)


class TestBOTeacher:
    """Step 27 Gate: BoTorch acquisition function runs."""

    def test_random_phase(self) -> None:
        """First N iterations should return random configs."""
        bo = BOTeacher(initial_random_configs=5, seed=42)

        for _ in range(5):
            discrete, continuous = bo.suggest()
            assert discrete.shape == (8,)
            assert continuous.shape == (19,)

    def test_bo_suggest_after_random(self) -> None:
        """After random phase, BO should suggest via GP + EI."""
        bo = BOTeacher(initial_random_configs=5, seed=42)

        # Collect random observations
        for i in range(10):
            discrete, continuous = bo.suggest()
            config_vec = np.concatenate([discrete.astype(np.float64), continuous])
            reward = float(np.random.randn())
            bo.observe(config_vec, reward)

        # Next suggestion should use BO (or fall back gracefully)
        discrete, continuous = bo.suggest()
        assert discrete.shape == (8,)
        assert continuous.shape == (19,)


class TestOuterLoop:
    """Gate 9: 10 outer iterations complete."""

    def test_10_outer_iterations_no_crash(self) -> None:
        """Run 10 outer iterations with PPO teacher — no crash."""
        student = AssetTemporalTransformer()
        teacher = PPOTeacherNetwork()

        history = train_outer_loop(
            student_network=student,
            teacher_network=teacher,
            outer_iterations=10,
            seed=42,
        )

        assert len(history["student_sharpe"]) == 10
        assert len(history["teacher_reward"]) == 10
        assert all(np.isfinite(s) for s in history["student_sharpe"])

    def test_10_iterations_without_teacher(self) -> None:
        """Run 10 outer iterations with random teacher (baseline)."""
        student = AssetTemporalTransformer()

        history = train_outer_loop(
            student_network=student,
            teacher_network=None,  # random teacher
            outer_iterations=10,
            seed=42,
        )

        assert len(history["student_sharpe"]) == 10
