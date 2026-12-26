"""Tests for properties the market needs before training in it is meaningful."""

from __future__ import annotations

import numpy as np

import atsm.agents.zoo  # noqa: F401  (registers the agent types)
from atsm.agents.teacher.config_validator import validate_teacher_config
from atsm.agents.teacher.reward import TeacherRewardCalculator
from atsm.agents.zoo.market_maker import MarketMakerAgent
from atsm.configs.loader import load_config
from atsm.core.registry import create_population, ensure_market_makers
from atsm.core.types import AgentConfig, AgentType, MarketConfig
from atsm.envs.market_env import MultiAssetMarketEnv

EQUAL = np.full(6, 1 / 6)


def _covered_assets(agents: list[AgentConfig]) -> set[int]:
    population = create_population(ensure_market_makers(agents, 5))
    return {a.asset_id for a in population if isinstance(a, MarketMakerAgent)}


def test_every_asset_has_a_market_maker() -> None:
    """Holds for any population, including those chosen by the teacher."""
    noise = AgentConfig(agent_type=AgentType.NOISE, count=3)
    makers = AgentConfig(agent_type=AgentType.MARKET_MAKER, count=2)
    assert _covered_assets([noise]) == set(range(5))
    assert _covered_assets([noise, makers]) == set(range(5))
    for seed in range(10):
        rng = np.random.default_rng(seed)
        discrete = np.array([rng.integers(0, k) for k in (11, 11, 11, 6, 11, 4, 3, 6)])
        _, agents, _ = validate_teacher_config(discrete, rng.uniform(-1, 1, 19))
        assert _covered_assets(agents) == set(range(5))


def test_traded_prices_follow_fundamentals() -> None:
    """The mean gap stays below one percent on every asset."""
    config = load_config("configs/mac.yaml")
    env = MultiAssetMarketEnv(config.market, agent_configs=config.agents, seed=11)
    env.reset(seed=11)
    gaps = []
    for _ in range(config.market.episode_length):
        *_, info = env.step(EQUAL)
        gaps.append(np.abs(info["mid_prices"] / info["fundamental_prices"] - 1))
    assert np.mean(gaps, axis=0).max() < 0.01


def test_owner_of_resting_order_learns_about_fill() -> None:
    """Market maker inventories mirror the student's purchases."""
    agents = [AgentConfig(agent_type=AgentType.MARKET_MAKER, count=5)]
    env = MultiAssetMarketEnv(
        MarketConfig(episode_length=100), agent_configs=agents, seed=1
    )
    env.reset(seed=1)
    for _ in range(100):
        *_, info = env.step(EQUAL)
    inventories = np.array([a.inventory for a in env._zoo_agents])
    assert info["positions"].sum() > 0
    assert (inventories < 0).any()


def test_difficulty_prefers_markets_below_recent_average() -> None:
    """The teacher is not rewarded for markets that are easier than usual."""

    def difficulty(sharpe: float) -> float:
        calc = TeacherRewardCalculator()
        for _ in range(30):
            calc.compute(1.0, np.zeros(27), 0.0)
        return calc.compute(sharpe, np.zeros(27), 0.0)[1]["raw_difficulty"]

    assert difficulty(0.7) > difficulty(1.0) > difficulty(1.3)
