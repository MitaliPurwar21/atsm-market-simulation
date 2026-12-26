"""Tests for the scaling of student observations."""

from __future__ import annotations

import numpy as np
import torch

import atsm.agents.zoo  # noqa: F401  (registers the agent types)
from atsm.agents.student.transformer import normalize_observation
from atsm.core.types import (
    PER_ASSET_DIM,
    PER_ASSET_L2_BOOK,
    AgentConfig,
    AgentType,
    MarketConfig,
)
from atsm.envs.market_env import MultiAssetMarketEnv


def _observations(steps: int = 60) -> torch.Tensor:
    agents = [
        AgentConfig(agent_type=AgentType.MARKET_MAKER, count=5),
        AgentConfig(agent_type=AgentType.NOISE, count=5),
    ]
    env = MultiAssetMarketEnv(
        MarketConfig(episode_length=steps), agent_configs=agents, seed=3
    )
    obs, _ = env.reset(seed=3)
    rows = [obs]
    for _ in range(steps - 1):
        obs, *_ = env.step(np.full(6, 1 / 6))
        rows.append(obs)
    return torch.tensor(np.array(rows), dtype=torch.float32)


def test_features_have_comparable_scale() -> None:
    """Raw values above 100 are mapped into a small finite range."""
    raw = _observations()
    scaled = normalize_observation(raw)
    assert raw.abs().max() > 90
    assert scaled.shape == raw.shape
    assert torch.isfinite(scaled).all()
    assert scaled.abs().max() <= 5.0


def test_prices_are_relative_to_mid() -> None:
    """Doubling an asset's price level leaves its price features unchanged."""
    raw = _observations()[-1:]
    doubled = raw.clone()
    start = PER_ASSET_L2_BOOK
    doubled[:, start : start + 50] *= 2
    doubled[:, 0:start:2] *= 2
    a = normalize_observation(raw)[:, :PER_ASSET_DIM]
    b = normalize_observation(doubled)[:, :PER_ASSET_DIM]
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
