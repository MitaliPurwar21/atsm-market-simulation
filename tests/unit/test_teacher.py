"""Tests for teacher PPO network and ZPD reward.

Step 24 Gate: Forward pass produces valid discrete samples + 19-dim continuous.
Step 25 Gate: Reward peaks at ZPD center, diversity penalizes repetition.

Source: PLAN Part 14, Steps 24-25
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from atsm.agents.teacher.ppo_teacher import PPOTeacherNetwork
from atsm.agents.teacher.reward import TeacherRewardCalculator, WelfordNormalizer
from atsm.core.constants import ZPD_SIGMA, ZPD_TARGET_BASE
from atsm.core.types import TEACHER_CONTINUOUS_DIM, TEACHER_DISCRETE_DIMS


# ===========================================================================
# Step 24: Teacher network
# ===========================================================================


class TestTeacherNetwork:
    """Step 24 Gate: Valid discrete samples + 19-dim continuous output."""

    @pytest.fixture
    def network(self) -> PPOTeacherNetwork:
        return PPOTeacherNetwork()

    def test_forward_shapes(self, network: PPOTeacherNetwork) -> None:
        """Forward pass produces correct output shapes."""
        obs = torch.randn(4, 200)
        logits, cont_mean, value = network(obs)

        assert logits.shape == (4, sum(TEACHER_DISCRETE_DIMS))
        assert cont_mean.shape == (4, TEACHER_CONTINUOUS_DIM)
        assert value.shape == (4, 1)

    def test_action_shape(self, network: PPOTeacherNetwork) -> None:
        """get_action_and_value produces 27-dim action (8 discrete + 19 continuous)."""
        obs = torch.randn(2, 200)
        action, log_prob, entropy, value, _ = network.get_action_and_value(obs)

        assert action.shape == (2, 27), f"Action shape: {action.shape}"
        assert log_prob.shape == (2,), f"Log prob shape: {log_prob.shape}"
        assert entropy.shape == (2,), f"Entropy shape: {entropy.shape}"
        assert value.shape == (2, 1), f"Value shape: {value.shape}"

    def test_discrete_actions_valid(self, network: PPOTeacherNetwork) -> None:
        """Discrete actions should be valid integers within their ranges."""
        obs = torch.randn(100, 200)
        action, _, _, _, _ = network.get_action_and_value(obs)

        for i, K in enumerate(TEACHER_DISCRETE_DIMS):
            discrete_vals = action[:, i].numpy()
            assert np.all(discrete_vals >= 0), f"Dim {i}: negative value"
            assert np.all(discrete_vals < K), f"Dim {i}: value >= {K}"
            # Should be integers (stored as float)
            assert np.allclose(
                discrete_vals, np.round(discrete_vals)
            ), f"Dim {i}: not integer"

    def test_continuous_actions_bounded(self, network: PPOTeacherNetwork) -> None:
        """Continuous actions should be in [-1, 1] range."""
        obs = torch.randn(100, 200)
        action, _, _, _, _ = network.get_action_and_value(obs)

        cont = action[:, len(TEACHER_DISCRETE_DIMS) :].numpy()
        assert np.all(cont >= -1.0), f"Continuous below -1: {cont.min()}"
        assert np.all(cont <= 1.0), f"Continuous above 1: {cont.max()}"

    def test_log_prob_is_combined(self, network: PPOTeacherNetwork) -> None:
        """Log prob should combine all discrete and continuous components."""
        obs = torch.randn(1, 200)

        # Re-evaluating the SAME action twice should give identical log_prob
        # (this tests consistency, not sampling vs re-evaluation)
        action, _, _, _, _ = network.get_action_and_value(obs)
        _, log_prob1, _, _, _ = network.get_action_and_value(obs, action=action)
        _, log_prob2, _, _, _ = network.get_action_and_value(obs, action=action)
        assert torch.allclose(log_prob1, log_prob2, atol=1e-5)

        # Log prob should be a scalar per batch element
        assert log_prob1.shape == (1,)

    def test_get_value(self, network: PPOTeacherNetwork) -> None:
        """get_value returns correct shape."""
        obs = torch.randn(3, 200)
        value = network.get_value(obs)
        assert value.shape == (3, 1)

    def test_discrete_entropy(self, network: PPOTeacherNetwork) -> None:
        """Discrete entropy should be positive (non-collapsed policy)."""
        obs = torch.randn(1, 200)
        entropy = network.get_discrete_entropy(obs)
        assert entropy > 0.0


# ===========================================================================
# Step 25: Teacher ZPD reward
# ===========================================================================


class TestTeacherReward:
    """Step 25 Gate: Reward peaks at ZPD center, diversity penalizes repetition."""

    def test_difficulty_peaks_at_target(self) -> None:
        """Difficulty signal should peak when student Sharpe equals target."""
        calc = TeacherRewardCalculator(burn_in_iterations=0)
        config = np.random.randn(27)

        # At target (0.3 when progress=0), difficulty should be ~1.0
        _, info_at_target = calc.compute(
            student_episode_sharpe=ZPD_TARGET_BASE,
            config_vector=config,
            training_progress=0.0,
        )

        # Far from target, difficulty should be much lower
        calc2 = TeacherRewardCalculator(burn_in_iterations=0)
        _, info_far = calc2.compute(
            student_episode_sharpe=ZPD_TARGET_BASE + 2.0,
            config_vector=config,
            training_progress=0.0,
        )

        assert info_at_target["raw_difficulty"] > info_far["raw_difficulty"]
        assert info_at_target["raw_difficulty"] == pytest.approx(1.0, abs=0.01)

    def test_difficulty_gaussian_shape(self) -> None:
        """Difficulty follows Gaussian centered at target."""
        calc = TeacherRewardCalculator(burn_in_iterations=0)
        config = np.random.randn(27)
        target = ZPD_TARGET_BASE  # 0.3

        difficulties = []
        sharpes = np.linspace(-1.0, 2.0, 50)
        for s in sharpes:
            c = TeacherRewardCalculator(burn_in_iterations=0)
            _, info = c.compute(
                student_episode_sharpe=s,
                config_vector=config,
                training_progress=0.0,
            )
            difficulties.append(info["raw_difficulty"])

        # Peak should be near the target
        peak_idx = np.argmax(difficulties)
        peak_sharpe = sharpes[peak_idx]
        assert abs(peak_sharpe - target) < 0.1, (
            f"Peak at sharpe={peak_sharpe}, expected near {target}"
        )

    def test_improvement_clamped_to_zero(self) -> None:
        """Improvement should be max(delta, 0) — never negative."""
        calc = TeacherRewardCalculator(burn_in_iterations=0)
        config = np.random.randn(27)

        # First episode: Sharpe = 1.0
        calc.compute(
            student_episode_sharpe=1.0,
            config_vector=config,
            training_progress=0.0,
        )

        # Second episode: Sharpe drops to 0.0 — improvement should be 0, not negative
        _, info = calc.compute(
            student_episode_sharpe=0.0,
            config_vector=config * 1.1,
            training_progress=0.0,
        )
        assert info["raw_improvement"] >= 0.0

    def test_reference_improvement_replaces_training_sharpe(self) -> None:
        """Progress on fixed markets counts, not the Sharpe ratio in easy ones."""
        calc = TeacherRewardCalculator(burn_in_iterations=0)
        _, info = calc.compute(
            student_episode_sharpe=3.0,
            config_vector=np.random.randn(27),
            training_progress=0.0,
            reference_improvement=-0.2,
        )
        assert info["raw_improvement"] == -0.2

    def test_diversity_penalizes_repetition(self) -> None:
        """Repeating the same config should reduce diversity."""
        calc = TeacherRewardCalculator(burn_in_iterations=0)
        config = np.ones(27)

        # First config: maximally diverse (no history)
        _, info1 = calc.compute(
            student_episode_sharpe=0.5,
            config_vector=config,
            training_progress=0.0,
        )

        # Same config again: diversity should drop
        _, info2 = calc.compute(
            student_episode_sharpe=0.5,
            config_vector=config,
            training_progress=0.0,
        )

        assert info1["raw_diversity"] > info2["raw_diversity"]
        assert info2["raw_diversity"] == pytest.approx(0.0, abs=0.01)

    def test_novel_config_high_diversity(self) -> None:
        """A completely different config should have high diversity."""
        calc = TeacherRewardCalculator(burn_in_iterations=0)

        # First config
        calc.compute(
            student_episode_sharpe=0.5,
            config_vector=np.ones(27),
            training_progress=0.0,
        )

        # Orthogonal config
        _, info = calc.compute(
            student_episode_sharpe=0.5,
            config_vector=-np.ones(27),
            training_progress=0.0,
        )
        assert info["raw_diversity"] > 0.5

    def test_burn_in_returns_zero(self) -> None:
        """During burn-in, reward should be 0.0."""
        calc = TeacherRewardCalculator(burn_in_iterations=5)
        config = np.random.randn(27)

        for i in range(5):
            reward, _ = calc.compute(
                student_episode_sharpe=0.5,
                config_vector=config,
                training_progress=0.0,
            )
            assert reward == 0.0, f"Burn-in iter {i}: reward={reward}"
            assert not calc.burn_in_complete

        # After burn-in, reward should be nonzero
        reward, _ = calc.compute(
            student_episode_sharpe=0.5,
            config_vector=config,
            training_progress=0.0,
        )
        assert calc.burn_in_complete

    def test_welford_normalizer(self) -> None:
        """Welford normalizer should track mean and sample variance correctly."""
        norm = WelfordNormalizer()
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        for v in values:
            norm.update(v)

        assert norm.mean == pytest.approx(3.0, abs=0.01)
        # M2 = sum((x - mean)^2) = 10.0; sample var = M2/(n-1) = 2.5
        assert norm._m2 == pytest.approx(10.0, abs=0.1)

        # Normalize: (5 - 3) / sqrt(2.5) ≈ 1.265
        normalized = norm.normalize(5.0)
        assert normalized == pytest.approx(2.0 / math.sqrt(2.5), abs=0.1)

    def test_collapse_detection(self) -> None:
        """Low entropy for too long should trigger entropy increase."""
        calc = TeacherRewardCalculator(burn_in_iterations=0)
        config = np.random.randn(27)
        initial_coeff = calc.entropy_coeff

        # Feed low entropy for COLLAPSE_PATIENCE iterations
        for _ in range(100):
            calc.compute(
                student_episode_sharpe=0.5,
                config_vector=config,
                training_progress=0.5,
                curriculum_entropy=0.1,  # below threshold 0.5
            )

        assert calc.entropy_coeff > initial_coeff
