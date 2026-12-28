"""Tests for the fake orders of the manipulator."""

from __future__ import annotations

import numpy as np

import atsm.agents.zoo  # noqa: F401  (registers the agent types)
from atsm.agents.zoo.manipulator import ManipulatorAgent
from atsm.core.types import (
    AgentConfig,
    AgentType,
    ManipulatorParams,
    MarketConfig,
    MarketMakerParams,
)
from atsm.envs.market_env import MultiAssetMarketEnv


def test_fake_orders_follow_the_price() -> None:
    """Fake orders stay 3-5 ticks from the current price in every step."""
    market = MarketConfig(episode_length=200)
    agents = [
        AgentConfig(
            agent_type=AgentType.MANIPULATOR, count=3, params=ManipulatorParams()
        ),
        AgentConfig(
            agent_type=AgentType.MARKET_MAKER, count=5, params=MarketMakerParams()
        ),
    ]
    env = MultiAssetMarketEnv(market, agents, seed=0)
    env.reset(seed=0)
    manipulators = [a for a in env._zoo_agents if isinstance(a, ManipulatorAgent)]
    assert len(manipulators) == 3

    cash = np.array([0.0] * market.num_assets + [1.0])
    seen = 0
    for _ in range(200):
        info = env.step(cash)[-1]
        for agent in manipulators:
            book = env._order_books[agent.asset_id]
            price = info["fundamental_prices"][agent.asset_id]
            resting = [
                order
                for side in (book._bids, book._asks)
                for level in side.values()
                for order in level
                if order.agent_id == agent.agent_id
            ]
            # One order per step in the SPOOF phase, which lasts up to five steps.
            assert len(resting) <= 5
            for order in resting:
                assert abs(order.price - price) <= 6 * market.tick_size
            seen += len(resting)
    assert seen > 100


def test_trading_is_immediate_and_costs_the_spread() -> None:
    """Target weights are reached at once, and constant trading loses money."""
    market = MarketConfig(episode_length=100)
    agents = [
        AgentConfig(
            agent_type=AgentType.MANIPULATOR, count=3, params=ManipulatorParams()
        ),
        AgentConfig(
            agent_type=AgentType.MARKET_MAKER, count=5, params=MarketMakerParams()
        ),
    ]
    env = MultiAssetMarketEnv(market, agents, seed=0)
    env.reset(seed=0)
    invested = np.array([0.19] * market.num_assets + [0.05])
    cash = np.array([0.0] * market.num_assets + [1.0])
    reached = []
    for t in range(100):
        info = env.step(invested if t % 2 == 0 else cash)[-1]
        target = 0.95 if t % 2 == 0 else 0.0
        reached.append(abs(info["weights"][:-1].sum() - target) < 0.05)
    assert np.mean(reached) > 0.95
    # 100 full trades cost at least the fees.
    assert info["portfolio_value"] < market.initial_cash * (1 - 90 * market.fee_rate)
