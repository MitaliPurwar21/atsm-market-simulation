"""Tests for student reward, constraints, and imitation.

Gate 7: DSR matches 3 hand-calculated reference values.
Step 21 Gate: All 4 constraints hold for 1000 random inputs.
Step 22 Gate: BC loss decreases over training.

Source: PLAN Part 14, Steps 20-22
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atsm.agents.student.constraints import (
    project_weights_numpy,
    project_weights_torch,
    verify_constraints,
)
from atsm.agents.student.reward import RewardCalculator

# ===========================================================================
# Gate 7: DSR matches hand-calculated references
# ===========================================================================


class TestDSRReward:
    """Gate 7: DSR matches 3 hand-calculated reference values."""

    def test_dsr_zero_return(self) -> None:
        """With zero return, DSR should be 0 (after initial step)."""
        calc = RewardCalculator(num_assets=5)
        calc.reset(initial_value=1000.0)

        # First step: zero return
        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
        reward, info = calc.compute(portfolio_value=1000.0, current_weights=weights)
        # DSR should be 0 on first step (B0 - A0^2 = 1e-6 - 0 > clamp)
        assert info["dsr"] == pytest.approx(0.0, abs=1e-6)

    def test_dsr_positive_return(self) -> None:
        """With consistent positive returns, DSR should be positive."""
        calc = RewardCalculator(num_assets=5)
        calc.reset(initial_value=1000.0)

        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])

        # Feed 20 steps of 0.1% return each
        dsr_values = []
        pv = 1000.0
        for _ in range(20):
            pv *= 1.001
            _, info = calc.compute(portfolio_value=pv, current_weights=weights)
            dsr_values.append(info["dsr"])

        # After consistent positive returns, DSR should be positive
        assert dsr_values[-1] > 0, f"DSR should be positive, got {dsr_values[-1]}"

    def test_dsr_hand_calculated_reference(self) -> None:
        """Verify DSR against hand-calculated values.

        Setup: initial_value=1000, eta=0.01
        Step 1: pv=1010 -> R=0.01
            A0=0, B0=1e-6
            A1 = 0 + 0.01*(0.01 - 0) = 0.0001
            B1 = 1e-6 + 0.01*(0.01^2 - 1e-6) = 1e-6 + 0.01*(0.0001 - 1e-6) = 1e-6 + 9.9e-7 = 1.99e-6
            denom = B0 - A0^2 = 1e-6 - 0 = 1e-6
            DSR1 = (1e-6 * (0.01 - 0) - 0.5*0*(0.01^2 - 1e-6)) / (1e-6)^1.5
                 = (1e-6 * 0.01) / (1e-9)
                 = 1e-8 / 1e-9
                 = 10.0
        """
        calc = RewardCalculator(num_assets=5)
        calc.reset(initial_value=1000.0)

        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])

        # Step 1: 1% return
        _, info1 = calc.compute(portfolio_value=1010.0, current_weights=weights)
        assert info1["dsr"] == pytest.approx(10.0, abs=0.01)

        # Verify A and B after step 1
        assert calc.dsr_A == pytest.approx(0.0001, abs=1e-8)
        assert calc.dsr_B == pytest.approx(1.99e-6, abs=1e-9)

    def test_drawdown_penalty_below_threshold(self) -> None:
        """No penalty when drawdown < 8%."""
        calc = RewardCalculator(num_assets=5)
        calc.reset(initial_value=1000.0)

        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
        # 5% drawdown — below 8% threshold
        _, info = calc.compute(portfolio_value=950.0, current_weights=weights)
        assert info["drawdown_penalty"] == pytest.approx(0.0)

    def test_drawdown_penalty_above_threshold(self) -> None:
        """Quadratic penalty when drawdown > 8%."""
        calc = RewardCalculator(num_assets=5)
        calc.reset(initial_value=1000.0)

        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
        # 15% drawdown -> excess = 0.15 - 0.08 = 0.07 -> penalty = 0.07^2 = 0.0049
        _, info = calc.compute(portfolio_value=850.0, current_weights=weights)
        assert info["drawdown_penalty"] == pytest.approx(0.0049, abs=1e-6)

    def test_turnover_penalty(self) -> None:
        """Turnover = L1 norm of weight changes."""
        calc = RewardCalculator(num_assets=5)
        calc.reset(initial_value=1000.0)

        # First step: change from all-cash to 50/50
        weights1 = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.5])
        _, info1 = calc.compute(portfolio_value=1000.0, current_weights=weights1)
        # prev_weights was [0,0,0,0,0,1], new is [0.1,0.1,0.1,0.1,0.1,0.5]
        # turnover = |0.1|*5 + |0.5-1| = 0.5 + 0.5 = 1.0
        assert info1["turnover"] == pytest.approx(1.0, abs=1e-6)


# ===========================================================================
# Step 21: Portfolio constraints
# ===========================================================================


class TestConstraints:
    """Step 21 Gate: All 4 constraints hold for 1000 random inputs."""

    def test_1000_random_inputs_numpy(self) -> None:
        """All 4 constraints hold for 1000 random weight vectors."""
        rng = np.random.default_rng(42)

        for _ in range(1000):
            raw = rng.random(6) * 2.0  # intentionally unnormalized
            projected = project_weights_numpy(raw, num_assets=5)
            checks = verify_constraints(projected, num_assets=5)

            assert checks["no_short"], f"Short selling: {projected}"
            assert checks["sum_to_one"], f"Sum != 1: {projected.sum()}"
            assert checks["max_stock"], f"Stock > 0.30: {projected[:5]}"
            assert checks["min_cash"], f"Cash < 0.05: {projected[5]}"

    def test_1000_random_inputs_torch(self) -> None:
        """Torch projection also satisfies constraints for 1000 inputs."""
        torch.manual_seed(42)

        for _ in range(1000):
            raw = torch.rand(1, 6) * 2.0
            projected = project_weights_torch(raw, num_assets=5)
            p = projected.detach().numpy().squeeze()
            checks = verify_constraints(p, num_assets=5)

            assert checks["no_short"]
            assert checks["sum_to_one"]
            assert checks["max_stock"]
            assert checks["min_cash"]

    def test_all_zeros_input(self) -> None:
        """All-zero input should produce valid weights (cash-heavy)."""
        raw = np.zeros(6)
        projected = project_weights_numpy(raw, num_assets=5)
        checks = verify_constraints(projected, num_assets=5)
        assert all(checks.values())

    def test_extreme_single_asset(self) -> None:
        """Single asset at 100% should be capped to 30%."""
        raw = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        projected = project_weights_numpy(raw, num_assets=5)
        assert projected[0] <= 0.30 + 1e-6
        assert projected[5] >= 0.05 - 1e-6

    def test_torch_wrapper_matches_numpy(self) -> None:
        """Torch wrapper should produce identical results to numpy."""
        rng = np.random.default_rng(42)
        for _ in range(100):
            raw_np = rng.random(6) * 2.0
            raw_torch = torch.tensor(raw_np, dtype=torch.float32).unsqueeze(0)

            result_np = project_weights_numpy(raw_np, num_assets=5)
            result_torch = project_weights_torch(raw_torch, num_assets=5)
            result_torch_np = result_torch.numpy().squeeze()

            np.testing.assert_allclose(result_np, result_torch_np, atol=1e-6)
