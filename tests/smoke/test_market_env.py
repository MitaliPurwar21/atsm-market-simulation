"""Smoke test for MultiAssetMarketEnv.

Gate 3: 1000-step smoke test, prices positive, no NaN.
Source: PLAN Part 14, Step 7
"""

from __future__ import annotations

import numpy as np
import pytest

from atsm.agents.zoo import noise  # noqa: F401  (registers the agent type)
from atsm.core.types import AgentConfig, AgentType, MarketConfig
from atsm.envs.market_env import MultiAssetMarketEnv


class TestMarketEnvSmokeTest:
    """Gate 3: 1000-step smoke test."""

    @pytest.fixture
    def env(self) -> MultiAssetMarketEnv:
        """Create a default market environment."""
        config = MarketConfig()
        env = MultiAssetMarketEnv(config=config, seed=42)
        return env

    def test_reset_returns_valid_observation(self, env: MultiAssetMarketEnv) -> None:
        """Reset returns observation of correct shape with no NaN."""
        obs, info = env.reset()
        assert obs.shape == (769,)
        assert not np.any(np.isnan(obs)), "NaN in initial observation"
        assert info["portfolio_value"] > 0

    def test_1000_steps_no_crash(self, env: MultiAssetMarketEnv) -> None:
        """Run 1000 steps with random actions — no crash, no NaN, prices positive."""
        obs, info = env.reset(seed=42)
        rng = np.random.default_rng(42)

        for step in range(1000):
            # Random portfolio weights (uniform, then normalize)
            raw = rng.random(6)
            weights = raw / raw.sum()
            obs, reward, terminated, truncated, info = env.step(weights)

            # Gate checks
            assert obs.shape == (769,), f"Step {step}: wrong obs shape {obs.shape}"
            assert not np.any(np.isnan(obs)), f"Step {step}: NaN in observation"
            assert np.isfinite(reward), f"Step {step}: non-finite reward {reward}"
            assert info["portfolio_value"] > 0, f"Step {step}: portfolio value <= 0"

            # Fundamental prices must stay positive
            fund_prices = info["fundamental_prices"]
            assert np.all(fund_prices > 0), f"Step {step}: negative fundamental price"

            if terminated or truncated:
                break

    def test_episode_truncates_at_1000(self, env: MultiAssetMarketEnv) -> None:
        """Episode should truncate (not terminate) at episode_length=1000."""
        obs, _ = env.reset(seed=123)
        rng = np.random.default_rng(123)

        truncated = False
        terminated = False
        for step in range(1001):
            raw = rng.random(6)
            weights = raw / raw.sum()
            obs, reward, terminated, truncated, info = env.step(weights)
            if terminated or truncated:
                break

        assert truncated, "Episode should truncate at 1000 steps"
        assert not terminated, "Episode should not terminate naturally"

    def test_portfolio_value_tracks_correctly(self, env: MultiAssetMarketEnv) -> None:
        """Portfolio value should equal cash + sum(positions * mid_prices)."""
        obs, info = env.reset(seed=42)

        # Start fully in cash
        assert info["portfolio_value"] == pytest.approx(1_000_000.0)
        assert info["cash"] == pytest.approx(1_000_000.0)
        assert np.all(info["positions"] == 0.0)

    def test_observation_space_matches(self, env: MultiAssetMarketEnv) -> None:
        """Observation should be within observation_space."""
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs), "Obs not in observation_space"

    def test_action_space_shape(self, env: MultiAssetMarketEnv) -> None:
        """Action space should be Box(6,)."""
        assert env.action_space.shape == (6,)

    def test_different_seeds_produce_different_trajectories(self) -> None:
        """Different seeds should produce different price paths."""
        config = MarketConfig()
        # Without agents nobody moves the book, so mid prices would stay equal.
        agents = [AgentConfig(agent_type=AgentType.NOISE, count=5)]
        env1 = MultiAssetMarketEnv(config=config, agent_configs=agents, seed=42)
        env2 = MultiAssetMarketEnv(config=config, agent_configs=agents, seed=999)

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=999)

        # Run a few steps with same action
        equal_weights = np.array([0.16, 0.16, 0.16, 0.16, 0.16, 0.20])
        for _ in range(10):
            obs1, _, _, _, _ = env1.step(equal_weights)
            obs2, _, _, _, _ = env2.step(equal_weights)

        # Observations should differ due to different RNG streams
        assert not np.allclose(obs1, obs2), "Different seeds produced identical trajectories"
