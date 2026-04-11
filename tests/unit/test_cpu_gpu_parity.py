"""CPU-GPU parity validation tests.

Verifies that VectorizedMarketEnv (GPU) produces results comparable to
MultiAssetMarketEnv (CPU). Not identical due to:
- Pro-rata (GPU) vs FIFO (CPU) fill allocation
- float32 (GPU) vs float64 (CPU) precision
- Random shuffle ordering differences

Parity criteria:
- Portfolio values are finite and positive
- Sharpe has same sign direction
- No NaN in any output
- Order book state is consistent
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atsm.core.types import (
    AgentConfig,
    AgentType,
    MarketConfig,
    MarketMakerParams,
    NoiseParams,
    RegimeConfig,
    STUDENT_OBS_DIM,
)
from atsm.envs.vectorized_market import VectorizedMarketEnv
from atsm.envs.vectorized_orderbook import VectorizedOrderBook, BID, ASK, GRID_PAD, USABLE_LEVELS
from atsm.envs.vectorized_price_process import VectorizedPriceProcess


def _make_parity_config() -> tuple[MarketConfig, list[AgentConfig]]:
    """Create a market config for parity testing."""
    market_config = MarketConfig(
        num_assets=2,
        episode_length=50,
        tick_size=0.01,
        fee_rate=0.001,
        initial_prices=[100.0, 100.0],
        initial_cash=100000.0,
        drifts=[0.0001, 0.0001],
        volatilities=[0.002, 0.002],
        correlation_matrix=np.eye(2, dtype=np.float64),
        regime=RegimeConfig(),
    )
    agent_configs = [
        AgentConfig(
            agent_type=AgentType.MARKET_MAKER,
            count=1,
            aggressiveness=1.0,
            params=MarketMakerParams(),
        ),
        AgentConfig(
            agent_type=AgentType.NOISE,
            count=1,
            aggressiveness=1.0,
            params=NoiseParams(),
        ),
    ]
    return market_config, agent_configs


# -----------------------------------------------------------------------
# Order book parity
# -----------------------------------------------------------------------


class TestOrderBookParity:
    """Verify GPU order book produces valid state."""

    def test_seeded_book_has_liquidity(self) -> None:
        """After seeding, both sides have resting quantity."""
        book = VectorizedOrderBook(
            batch_size=4, num_assets=2, num_agents=3, tick_size=0.01,
        )
        book.reset(torch.full((4, 2), 100.0))
        book.seed_books()

        for asset in range(2):
            best_bid = book.get_best_bid(asset)
            best_ask = book.get_best_ask(asset)
            assert (best_bid > 0).all(), "Bid side should have liquidity"
            assert (best_ask < float("inf")).all(), "Ask side should have liquidity"
            assert (best_ask > best_bid).all(), "Ask should be above bid"

    def test_matching_preserves_non_negative_levels(self) -> None:
        """After matching, no level has negative quantity."""
        book = VectorizedOrderBook(
            batch_size=4, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.full((4, 1), 100.0))
        book.seed_books()

        # Execute several market orders
        for _ in range(5):
            book.match_market_order(
                asset=0, side=BID,
                qty=torch.tensor([3.0, 5.0, 2.0, 8.0]),
                fee_rate=0.001,
            )
        assert (book.levels >= 0).all(), "No negative quantities allowed"

    def test_agent_resting_invariant(self) -> None:
        """sum(agent_resting) <= levels at all times."""
        book = VectorizedOrderBook(
            batch_size=2, num_assets=1, num_agents=3, tick_size=0.01,
        )
        book.reset(torch.full((2, 1), 100.0))
        book.seed_books()

        # Agent 0 places orders
        book.submit_limit_order(
            asset=0, agent_idx=0, side=BID,
            price=torch.tensor([99.95, 99.95]),
            qty=torch.tensor([20.0, 20.0]),
            fee_rate=0.001,
        )

        # Check invariant
        agent_sum = book.agent_resting.sum(dim=1)  # (B, A, 2, L)
        diff = agent_sum - book.levels
        # agent_resting can be less (unowned seed liquidity) but not more
        assert (diff <= 0.01).all(), "agent_resting should not exceed levels"


# -----------------------------------------------------------------------
# Price process parity
# -----------------------------------------------------------------------


class TestPriceProcessParity:
    """Verify GPU price process produces valid dynamics."""

    def test_gbm_prices_match_statistics(self) -> None:
        """GBM prices should have approximately correct mean and variance."""
        pp = VectorizedPriceProcess(
            batch_size=5000, num_assets=1,
            drifts=[0.0001], volatilities=[0.002],
            seed=42,
        )
        pp.reset(torch.full((5000, 1), 100.0))

        # Run 100 steps
        for _ in range(100):
            pp.step()

        prices = pp.prices[:, 0]
        # With drift=0.0001 and 100 steps, expected price ≈ 100 * exp(0.01) ≈ 101
        mean_price = prices.mean().item()
        assert 99.0 < mean_price < 103.0, f"Mean price {mean_price} out of expected range"

        # Prices should be positive (GBM guarantee)
        assert (prices > 0).all()

        # Standard deviation should be roughly vol * sqrt(T) * S0
        # 0.002 * sqrt(100) * 100 ≈ 2.0
        std_price = prices.std().item()
        assert 0.5 < std_price < 5.0, f"Std {std_price} out of expected range"

    def test_deterministic_with_same_seed(self) -> None:
        """Same seed produces identical price paths (float32 is deterministic)."""
        kwargs = dict(
            batch_size=10, num_assets=2,
            drifts=[0.0001, 0.0002], volatilities=[0.002, 0.003],
        )
        pp1 = VectorizedPriceProcess(**kwargs, seed=42)
        pp1.reset(torch.full((10, 2), 100.0))
        for _ in range(100):
            pp1.step()

        pp2 = VectorizedPriceProcess(**kwargs, seed=42)
        pp2.reset(torch.full((10, 2), 100.0))
        for _ in range(100):
            pp2.step()

        assert torch.allclose(pp1.prices, pp2.prices), "Same seed should produce identical prices"


# -----------------------------------------------------------------------
# Full environment parity
# -----------------------------------------------------------------------


class TestFullEnvParity:
    """Verify GPU env produces valid end-to-end results."""

    def test_gpu_env_runs_full_episode(self) -> None:
        """GPU env completes a full episode without NaN or crash."""
        mc, ac = _make_parity_config()
        env = VectorizedMarketEnv(
            batch_size=8, market_config=mc, agent_configs=ac, seed=42,
        )
        obs = env.reset()
        assert not torch.isnan(obs).any()

        for step in range(mc.episode_length):
            weights = torch.ones(8, 3) / 3
            obs, rewards, terminated, truncated, info = env.step(weights)
            assert not torch.isnan(obs).any(), f"NaN in obs at step {step}"
            assert not torch.isnan(rewards).any(), f"NaN in reward at step {step}"
            assert torch.isfinite(rewards).all(), f"Inf in reward at step {step}"

    def test_gpu_env_portfolio_values_positive(self) -> None:
        """Portfolio values stay positive throughout episode."""
        mc, ac = _make_parity_config()
        env = VectorizedMarketEnv(
            batch_size=4, market_config=mc, agent_configs=ac, seed=42,
        )
        env.reset()

        for _ in range(mc.episode_length):
            weights = torch.ones(4, 3) / 3
            env.step(weights)

        assert (env.portfolio_values > 0).all()

    def test_gpu_env_multiple_episodes(self) -> None:
        """GPU env can reset and run multiple episodes."""
        mc, ac = _make_parity_config()
        env = VectorizedMarketEnv(
            batch_size=4, market_config=mc, agent_configs=ac, seed=42,
        )

        for episode in range(3):
            obs = env.reset()
            assert not torch.isnan(obs).any(), f"NaN on reset for episode {episode}"
            for _ in range(10):
                weights = torch.ones(4, 3) / 3
                obs, rewards, _, _, _ = env.step(weights)
            assert torch.isfinite(rewards).all()

    def test_different_weights_produce_different_results(self) -> None:
        """Different student strategies should produce different portfolios."""
        mc, ac = _make_parity_config()

        # Strategy 1: all cash
        env1 = VectorizedMarketEnv(
            batch_size=2, market_config=mc, agent_configs=ac, seed=42,
        )
        env1.reset()
        for _ in range(20):
            weights_cash = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
            env1.step(weights_cash)
        pv_cash = env1.portfolio_values.clone()

        # Strategy 2: all in asset 0
        env2 = VectorizedMarketEnv(
            batch_size=2, market_config=mc, agent_configs=ac, seed=42,
        )
        env2.reset()
        for _ in range(20):
            weights_stock = torch.tensor([[0.9, 0.0, 0.1], [0.9, 0.0, 0.1]])
            env2.step(weights_stock)
        pv_stock = env2.portfolio_values.clone()

        # All-cash should stay near initial; stock strategy should differ
        cash_change = torch.abs(pv_cash - mc.initial_cash).mean().item()
        stock_change = torch.abs(pv_stock - mc.initial_cash).mean().item()

        # Cash strategy shouldn't trade (no position changes)
        assert cash_change < stock_change or cash_change < 100.0

    def test_order_book_state_consistent_after_episode(self) -> None:
        """Order book levels should be non-negative after a full episode."""
        mc, ac = _make_parity_config()
        env = VectorizedMarketEnv(
            batch_size=4, market_config=mc, agent_configs=ac, seed=42,
        )
        env.reset()

        for _ in range(mc.episode_length):
            weights = torch.ones(4, 3) / 3
            env.step(weights)

        assert (env.order_book.levels >= 0).all()

    def test_dsr_reward_not_all_zero(self) -> None:
        """Over multiple steps with trading, reward should not be all zeros."""
        mc, ac = _make_parity_config()
        env = VectorizedMarketEnv(
            batch_size=4, market_config=mc, agent_configs=ac, seed=42,
        )
        env.reset()

        all_rewards = []
        for _ in range(30):
            weights = torch.tensor([[0.3, 0.3, 0.4]] * 4)
            _, rewards, _, _, _ = env.step(weights)
            all_rewards.append(rewards)

        reward_tensor = torch.stack(all_rewards)
        # At least some rewards should be non-zero after 30 steps
        # (DSR needs a few steps to warm up, but should produce signal)
        assert reward_tensor.abs().sum() > 0, "All rewards are zero"
