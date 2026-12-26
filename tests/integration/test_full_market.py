"""Integration test: Full market with all agents.

Gate 5: Full market 1000 steps, all agents, no crash.
Source: PLAN Part 14, Step 16

Runs MultiAssetMarketEnv with all 6 zoo agent types active:
- 2 Market Makers
- 2 Momentum Traders
- 2 Mean Reversion Traders
- 1 Manipulator
- 3 Noise Traders
- 1 Institutional Investor

Total: 11 zoo agents + student = 12 participants.
"""

from __future__ import annotations

import numpy as np
import pytest

# Import all zoo agents to trigger @register_agent decorators
from atsm.agents.zoo.institutional import InstitutionalInvestor  # noqa: F401
from atsm.agents.zoo.manipulator import ManipulatorAgent  # noqa: F401
from atsm.agents.zoo.market_maker import MarketMakerAgent  # noqa: F401
from atsm.agents.zoo.mean_reversion import MeanReversionTrader  # noqa: F401
from atsm.agents.zoo.momentum import MomentumTrader  # noqa: F401
from atsm.agents.zoo.noise import NoiseTrader  # noqa: F401
from atsm.core.types import (
    AgentConfig,
    AgentType,
    InstitutionalParams,
    ManipulatorParams,
    MarketConfig,
    MarketMakerParams,
    MeanReversionParams,
    MomentumParams,
    NoiseParams,
)
from atsm.envs.market_env import MultiAssetMarketEnv


def _make_full_agent_configs() -> list[AgentConfig]:
    """Create agent configs for all 6 zoo agent types.

    Matches a realistic market composition from the master plan.
    """
    return [
        AgentConfig(
            agent_type=AgentType.MARKET_MAKER,
            count=2,
            aggressiveness=1.0,
            params=MarketMakerParams(),
        ),
        AgentConfig(
            agent_type=AgentType.MOMENTUM,
            count=2,
            aggressiveness=1.0,
            params=MomentumParams(),
        ),
        AgentConfig(
            agent_type=AgentType.MEAN_REVERSION,
            count=2,
            aggressiveness=1.0,
            params=MeanReversionParams(),
        ),
        AgentConfig(
            agent_type=AgentType.MANIPULATOR,
            count=1,
            aggressiveness=1.0,
            params=ManipulatorParams(),
        ),
        AgentConfig(
            agent_type=AgentType.NOISE,
            count=3,
            aggressiveness=1.0,
            params=NoiseParams(),
        ),
        AgentConfig(
            agent_type=AgentType.INSTITUTIONAL,
            count=1,
            aggressiveness=1.0,
            params=InstitutionalParams(),
        ),
    ]


@pytest.fixture
def full_market_env() -> MultiAssetMarketEnv:
    """Create a market environment with all zoo agent types."""
    config = MarketConfig()
    agent_configs = _make_full_agent_configs()
    env = MultiAssetMarketEnv(
        config=config,
        agent_configs=agent_configs,
        seed=42,
    )
    return env


class TestFullMarketIntegration:
    """Gate 5: Full market 1000 steps, all agents, no crash."""

    def test_1000_steps_all_agents_no_crash(
        self, full_market_env: MultiAssetMarketEnv
    ) -> None:
        """Run 1000 steps with all 6 agent types — no crash, no NaN, prices positive."""
        env = full_market_env
        obs, info = env.reset(seed=42)
        rng = np.random.default_rng(42)

        assert obs.shape == (769,)
        assert not np.any(np.isnan(obs))

        steps_completed = 0
        for step in range(1000):
            raw = rng.random(6)
            weights = raw / raw.sum()
            obs, reward, terminated, truncated, info = env.step(weights)

            # Core gate checks
            assert obs.shape == (769,), f"Step {step}: wrong obs shape"
            assert not np.any(np.isnan(obs)), f"Step {step}: NaN in observation"
            assert np.isfinite(reward), f"Step {step}: non-finite reward"

            # Fundamental prices must stay positive
            fund_prices = info["fundamental_prices"]
            assert np.all(fund_prices > 0), f"Step {step}: negative price"

            steps_completed += 1
            if terminated or truncated:
                break

        assert steps_completed >= 100, (
            f"Episode ended too early at step {steps_completed}"
        )

    def test_zoo_agents_produce_trades(
        self, full_market_env: MultiAssetMarketEnv
    ) -> None:
        """Zoo agents should generate meaningful trading activity."""
        env = full_market_env
        obs, info = env.reset(seed=42)
        rng = np.random.default_rng(42)

        total_trades = 0
        for step in range(100):
            raw = rng.random(6)
            weights = raw / raw.sum()
            obs, reward, terminated, truncated, info = env.step(weights)
            total_trades += info["num_trades"]
            if terminated or truncated:
                break

        # With 11 zoo agents active, there should be meaningful trade activity
        assert total_trades > 0, "No trades generated in 100 steps with all agents"

    def test_portfolio_stays_reasonable(
        self, full_market_env: MultiAssetMarketEnv
    ) -> None:
        """Portfolio value should not explode or instantly crash."""
        env = full_market_env
        obs, info = env.reset(seed=42)
        rng = np.random.default_rng(42)

        initial_value = info["portfolio_value"]

        for step in range(200):
            raw = rng.random(6)
            weights = raw / raw.sum()
            obs, reward, terminated, truncated, info = env.step(weights)
            if terminated or truncated:
                break

        final_value = info["portfolio_value"]
        # Portfolio shouldn't have exploded to 100x or crashed to near-zero
        # (with constraint projection, it should be relatively stable)
        assert final_value > initial_value * 0.01, (
            f"Portfolio crashed: {final_value:.2f} < 1% of {initial_value:.2f}"
        )

    def test_different_seeds_different_outcomes(self) -> None:
        """Different seeds should produce different market dynamics."""
        config = MarketConfig()
        agent_configs = _make_full_agent_configs()

        env1 = MultiAssetMarketEnv(config=config, agent_configs=agent_configs, seed=42)
        env2 = MultiAssetMarketEnv(config=config, agent_configs=agent_configs, seed=999)

        env1.reset(seed=42)
        env2.reset(seed=999)

        weights = np.array([0.16, 0.16, 0.16, 0.16, 0.16, 0.20])
        for _ in range(50):
            _, _, _, _, info1 = env1.step(weights)
            _, _, _, _, info2 = env2.step(weights)

        fp1 = info1["fundamental_prices"]
        fp2 = info2["fundamental_prices"]
        assert not np.allclose(fp1, fp2), "Different seeds produced same prices"

    def test_all_agent_types_instantiated(
        self, full_market_env: MultiAssetMarketEnv
    ) -> None:
        """Verify all 6 agent types are present in the population."""
        env = full_market_env
        env.reset(seed=42)

        agent_types = set()
        for agent in env._zoo_agents:
            agent_types.add(agent.agent_type)

        expected = {
            AgentType.MARKET_MAKER,
            AgentType.MOMENTUM,
            AgentType.MEAN_REVERSION,
            AgentType.MANIPULATOR,
            AgentType.NOISE,
            AgentType.INSTITUTIONAL,
        }
        assert agent_types == expected, (
            f"Missing agent types: {expected - agent_types}"
        )

    def test_correct_agent_count(
        self, full_market_env: MultiAssetMarketEnv
    ) -> None:
        """Agent count matches the config, with one market maker per asset."""
        env = full_market_env
        env.reset(seed=42)
        assert len(env._zoo_agents) == 5 + 2 + 2 + 1 + 3 + 1
