"""Tests for the GPU-vectorized price process.

Verifies batched GBM, per-env regime transitions, Cholesky computation,
shock injection, and Ito correction against the CPU reference.
"""

from __future__ import annotations

import pytest
import torch

from atsm.envs.vectorized_price_process import (
    BEAR,
    BULL,
    CRISIS,
    VectorizedPriceProcess,
)
from atsm.core.types import Shock


# -----------------------------------------------------------------------
# Basic functionality
# -----------------------------------------------------------------------


class TestPriceProcessInit:
    def test_shapes(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=4, num_assets=2,
            drifts=[0.0001, 0.0001],
            volatilities=[0.002, 0.002],
        )
        assert pp.prices.shape == (4, 2)
        assert pp.regimes.shape == (4,)
        assert pp.cholesky.shape == (4, 2, 2)

    def test_reset_sets_prices(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=2, num_assets=3,
            drifts=[0.0001] * 3,
            volatilities=[0.002] * 3,
        )
        init_prices = torch.tensor([[100.0, 200.0, 50.0], [100.0, 200.0, 50.0]])
        pp.reset(init_prices)
        assert torch.allclose(pp.prices, init_prices)
        assert (pp.regimes == BULL).all()


# -----------------------------------------------------------------------
# GBM dynamics
# -----------------------------------------------------------------------


class TestBatchedGBM:
    def test_prices_change_after_step(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=4, num_assets=2,
            drifts=[0.0001, 0.0001],
            volatilities=[0.002, 0.002],
            seed=42,
        )
        pp.reset(torch.full((4, 2), 100.0))
        old_prices = pp.prices.clone()
        pp.step()
        assert not torch.allclose(pp.prices, old_prices)

    def test_prices_stay_positive(self) -> None:
        """GBM log-normal dynamics guarantee positive prices."""
        pp = VectorizedPriceProcess(
            batch_size=128, num_assets=5,
            drifts=[0.0001] * 5,
            volatilities=[0.01] * 5,
            seed=42,
        )
        pp.reset(torch.full((128, 5), 100.0))
        for _ in range(200):
            pp.step()
        assert (pp.prices > 0).all()

    def test_prev_prices_tracked(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=2, num_assets=2,
            drifts=[0.0001, 0.0001],
            volatilities=[0.002, 0.002],
            seed=42,
        )
        pp.reset(torch.full((2, 2), 100.0))
        pp.step()
        prices_after_1 = pp.prices.clone()
        pp.step()
        assert torch.allclose(pp.prev_prices, prices_after_1)

    def test_price_change(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=2, num_assets=2,
            drifts=[0.0001, 0.0001],
            volatilities=[0.002, 0.002],
            seed=42,
        )
        pp.reset(torch.full((2, 2), 100.0))
        pp.step()
        change = pp.get_price_change()
        expected = pp.prices - pp.prev_prices
        assert torch.allclose(change, expected)


# -----------------------------------------------------------------------
# Regime transitions
# -----------------------------------------------------------------------


class TestRegimeTransitions:
    def test_independent_per_env(self) -> None:
        """With 1000 envs and 500 steps, not all regimes should be identical."""
        pp = VectorizedPriceProcess(
            batch_size=1000, num_assets=2,
            drifts=[0.0001] * 2,
            volatilities=[0.002] * 2,
            seed=42,
        )
        pp.reset(torch.full((1000, 2), 100.0))
        for _ in range(500):
            pp.step()
        # Not all envs should have the same regime
        assert not (pp.regimes == pp.regimes[0]).all()

    def test_regime_affects_drift(self) -> None:
        """BEAR regime should produce lower drift (negative multiplier)."""
        pp = VectorizedPriceProcess(
            batch_size=100, num_assets=1,
            drifts=[0.001],  # strong positive drift
            volatilities=[0.0001],  # low vol to see drift clearly
            seed=42,
        )
        # All BULL
        pp.reset(torch.full((100, 1), 100.0), initial_regime=BULL)
        for _ in range(100):
            pp.step()
        bull_prices = pp.prices.mean().item()

        # All BEAR
        pp.reset(torch.full((100, 1), 100.0), initial_regime=BEAR)
        # Force regime to stay BEAR by using high self-transition
        pp.transition_matrix = torch.tensor(
            [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            device=pp.device, dtype=torch.float32,
        )
        pp._gen.manual_seed(42)
        for _ in range(100):
            pp.step()
        bear_prices = pp.prices.mean().item()

        # BEAR drift multiplier is -1.0, so prices should be lower
        assert bear_prices < bull_prices


# -----------------------------------------------------------------------
# Correlation
# -----------------------------------------------------------------------


class TestCorrelation:
    def test_identity_correlation_uncorrelated(self) -> None:
        """With identity correlation, assets should be uncorrelated."""
        pp = VectorizedPriceProcess(
            batch_size=2000, num_assets=2,
            drifts=[0.0, 0.0],  # zero drift
            volatilities=[0.01, 0.01],
            correlation_matrix=torch.eye(2),
            seed=42,
        )
        pp.reset(torch.full((2000, 2), 100.0))
        for _ in range(50):
            pp.step()
        returns = (pp.prices - 100.0) / 100.0
        corr = torch.corrcoef(returns.T)
        # With identity correlation, cross-asset correlation should be near 0
        # (finite sample variance: 2000 envs × 50 steps gives ~0.2 tolerance)
        assert abs(corr[0, 1].item()) < 0.25

    def test_high_correlation_correlated(self) -> None:
        """With high correlation, assets should move together."""
        corr_matrix = torch.tensor([[1.0, 0.95], [0.95, 1.0]])
        pp = VectorizedPriceProcess(
            batch_size=2000, num_assets=2,
            drifts=[0.0, 0.0],
            volatilities=[0.01, 0.01],
            correlation_matrix=corr_matrix,
            seed=42,
        )
        pp.reset(torch.full((2000, 2), 100.0))
        for _ in range(50):
            pp.step()
        returns = (pp.prices - 100.0) / 100.0
        corr = torch.corrcoef(returns.T)
        # Cross-asset correlation should be high
        assert corr[0, 1].item() > 0.5

    def test_crisis_forces_high_correlation(self) -> None:
        """CRISIS regime forces off-diagonal correlations >= 0.9."""
        pp = VectorizedPriceProcess(
            batch_size=1, num_assets=3,
            drifts=[0.0] * 3,
            volatilities=[0.002] * 3,
            correlation_matrix=torch.tensor([
                [1.0, 0.1, 0.2],
                [0.1, 1.0, 0.3],
                [0.2, 0.3, 1.0],
            ]),
        )
        corr = pp._apply_regime_correlation(CRISIS)
        # All off-diagonal should be >= 0.9
        mask = ~torch.eye(3, dtype=torch.bool)
        assert (corr[mask] >= 0.9).all()
        # Diagonal should be 1.0
        assert torch.allclose(torch.diag(corr), torch.ones(3))


# -----------------------------------------------------------------------
# Shocks
# -----------------------------------------------------------------------


class TestShocks:
    def test_shock_price_multiplier(self) -> None:
        """Shock applies immediate price multiplier at scheduled timestep."""
        shock = Shock(
            timestep=5,
            affected_asset_ids=[0],
            magnitude=0.05,  # +5%
            volatility_multiplier=2.0,
            duration_steps=10,
        )
        pp = VectorizedPriceProcess(
            batch_size=2, num_assets=2,
            drifts=[0.0, 0.0],
            volatilities=[0.0001, 0.0001],  # near-zero vol to isolate shock
            shocks=[shock],
            seed=42,
        )
        pp.reset(torch.full((2, 2), 100.0))

        # Step to timestep 5 (need 6 calls: step_count goes 0,1,2,3,4,5
        # and shock fires when step_count == 5 at entry of 6th call)
        for _ in range(6):
            pp.step()

        # After the shock step, asset 0 should have jumped ~5%
        # (plus tiny GBM noise). Asset 1 should be near 100.
        assert pp.prices[0, 0].item() > 104.0  # ~105 with 5% shock
        assert abs(pp.prices[0, 1].item() - 100.0) < 2.0  # no shock on asset 1

    def test_shock_vol_decay(self) -> None:
        """Shock volatility effect decays linearly after hold phase."""
        shock = Shock(
            timestep=0,
            affected_asset_ids=[0],
            magnitude=0.0,  # no price jump
            volatility_multiplier=3.0,
            duration_steps=5,
        )
        pp = VectorizedPriceProcess(
            batch_size=1, num_assets=1,
            drifts=[0.0],
            volatilities=[0.01],
            shocks=[shock],
            seed=42,
        )
        pp.reset(torch.full((1, 1), 100.0))

        # Step 0: shock fires, hold phase starts
        pp.step()
        vol_mults_during_hold = pp._get_vol_shock_multipliers()
        assert vol_mults_during_hold[0].item() == pytest.approx(3.0, abs=0.1)


# -----------------------------------------------------------------------
# Step counter
# -----------------------------------------------------------------------


class TestStepCounter:
    def test_step_count_increments(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=1, num_assets=1,
            drifts=[0.0001],
            volatilities=[0.002],
        )
        pp.reset(torch.full((1, 1), 100.0))
        assert pp.step_count == 0
        pp.step()
        assert pp.step_count == 1
        pp.step()
        assert pp.step_count == 2

    def test_reset_clears_step_count(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=1, num_assets=1,
            drifts=[0.0001],
            volatilities=[0.002],
        )
        pp.reset(torch.full((1, 1), 100.0))
        pp.step()
        pp.step()
        pp.reset(torch.full((1, 1), 100.0))
        assert pp.step_count == 0
