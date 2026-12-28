"""Direct gradient training of the student.

The student's portfolio is too small to move prices, so the return of any other
portfolio at the same prices is known. The Sharpe ratio of an episode is then a
differentiable function of the policy's weights and can be maximized directly,
as in Moody & Saffell (2001), "Learning to trade via direct reinforcement".

A policy gradient based on sampled actions (PPO) has to find the effect of small
random weight changes in the noise of market returns, which did not succeed
within the number of steps available here.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from atsm.agents.student.transformer import AssetTemporalTransformer
from atsm.core.constants import (
    CONSTRAINT_MAX_ITERATIONS,
    MAX_SINGLE_ASSET_WEIGHT,
    MIN_CASH_WEIGHT,
)
from atsm.core.types import AgentConfig, MarketConfig, Regime
from atsm.envs.market_env import MultiAssetMarketEnv

# Seeds of the reference episodes. Training episodes use seeds below 100,000 and
# evaluation episodes seeds from 1,000,001.
REFERENCE_SEED_START = 4_000_001

# Half of the usual bid-ask spread relative to the price, paid on every trade.
HALF_SPREAD = 0.00025

# Observations, asset returns and trading cost of one episode.
Episode = tuple[NDArray[np.float32], NDArray[np.float32], float]


def long_run_regimes(market: MarketConfig) -> NDArray[np.float64]:
    """Share of time the market spends in each regime in the long run."""
    transitions = np.asarray(market.regime.transition_probs, dtype=np.float64)
    size = len(transitions)
    # Solve p = p T together with sum(p) = 1.
    system = np.vstack([transitions.T - np.eye(size), np.ones(size)])
    target = np.append(np.zeros(size), 1.0)
    shares = np.clip(np.linalg.lstsq(system, target, rcond=None)[0], 0.0, None)
    return np.asarray(shares / shares.sum(), dtype=np.float64)


def with_initial_regime(market: MarketConfig, regime: Regime) -> MarketConfig:
    """Copy of a market that starts in the given regime."""
    return replace(market, regime=replace(market.regime, initial=regime))


def with_random_start(market: MarketConfig, seed: int) -> MarketConfig:
    """Copy of a market whose starting regime is drawn from its long-run shares.

    Regimes last for hundreds of steps. If every episode started in a bull
    market, about 40% of the episodes would contain no other regime and the
    student would mostly learn to stay invested.
    """
    rng = np.random.default_rng((seed, 1))  # independent of the episode itself
    return with_initial_regime(
        market, Regime(int(rng.choice(len(Regime), p=long_run_regimes(market))))
    )


class _Limit(torch.autograd.Function):
    """Limit values from below and above without losing the gradient there.

    The gradient of a plain clamp is zero outside the limits, so a weight that is
    too large could never be reduced again. Here the gradient passes whenever it
    points back into the allowed range.
    """

    @staticmethod
    def forward(
        ctx: Any, values: torch.Tensor, low: torch.Tensor, high: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(values <= low, values >= high)
        return torch.minimum(torch.maximum(values, low), high)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        below, above = ctx.saved_tensors
        # Gradient descent lowers a value if its gradient is positive.
        grad = torch.where(above, grad.clamp(min=0.0), grad)
        return torch.where(below, grad.clamp(max=0.0), grad), None, None


def feasible_weights(weights: torch.Tensor) -> torch.Tensor:
    """Differentiable version of the environment's portfolio limits.

    Gives the same result as project_weights: stocks are capped, cash has a
    minimum, and the difference is spread over the other positions in
    proportion to their weights.

    Args:
        weights: Policy output, shape (..., num_assets + 1), cash last.

    Returns:
        Weights within the limits, same shape.
    """
    low = torch.zeros_like(weights)
    low[..., -1] = MIN_CASH_WEIGHT
    high = torch.full_like(weights, MAX_SINGLE_ASSET_WEIGHT)
    high[..., -1] = 1.0
    for _ in range(CONSTRAINT_MAX_ITERATIONS):
        limited = (weights < low) | (weights > high)
        if not limited.any():
            break
        weights = _Limit.apply(weights, low, high)
        fixed = (weights * limited).sum(dim=-1, keepdim=True)
        free = (weights * ~limited).sum(dim=-1, keepdim=True)
        weights = torch.where(
            limited, weights, weights * (1.0 - fixed) / free.clamp(min=1e-8)
        )
    return weights / weights.sum(dim=-1, keepdim=True)


def episode_sharpe(
    weights: torch.Tensor, asset_returns: torch.Tensor, fee_rate: float | torch.Tensor
) -> torch.Tensor:
    """Annualized Sharpe ratio of holding the given weights, after fees.

    Args:
        weights: Policy output, shape (episodes, steps, num_assets + 1).
        asset_returns: Return of each asset after each step,
            shape (episodes, steps, num_assets).
        fee_rate: Proportional cost per trade, one value or shape (episodes, 1).

    Returns:
        Sharpe ratio of each episode, shape (episodes,).
    """
    stocks = feasible_weights(weights)[..., :-1]

    before = torch.cat([torch.zeros_like(stocks[:, :1]), stocks[:, :-1]], dim=1)
    fees = fee_rate * (stocks - before).abs().sum(dim=-1)
    returns = (stocks * asset_returns).sum(dim=-1) - fees
    return returns.mean(dim=1) / (returns.std(dim=1) + 1e-8) * np.sqrt(252)


class RecentEpisodes:
    """The latest episodes, replayed to average each update over several of them.

    The gradient of a single episode is so noisy that one update could push the
    policy into a constant output from which it did not recover. Replaying is
    valid because the student's trades do not change the prices.
    """

    def __init__(self, capacity: int = 32, batch_size: int = 4) -> None:
        """Create an empty store.

        Args:
            capacity: Number of episodes kept.
            batch_size: Number of episodes per update, including the newest.
        """
        self._episodes: deque[Episode] = deque(maxlen=capacity)
        self._batch_size = batch_size
        self._added = 0

    def add(
        self,
        observations: NDArray[np.float32],
        prices: NDArray[np.float64],
        fee_rate: float,
    ) -> None:
        """Store an episode.

        Args:
            observations: Observations, shape (steps, obs_dim).
            prices: Fundamental price after each step, shape (steps, num_assets).
            fee_rate: Proportional cost per trade (fee and half spread).
        """
        returns = (prices[1:] / prices[:-1] - 1.0).astype(np.float32)
        self._episodes.append((observations[:-1], returns, fee_rate))
        self._added += 1

    def batch(self) -> list[Episode]:
        """The newest episode and a random choice of the stored ones."""
        rng = np.random.default_rng(self._added)
        others = rng.integers(len(self._episodes), size=self._batch_size - 1)
        chosen = [self._episodes[-1]] + [self._episodes[int(i)] for i in others]
        steps = min(len(returns) for _, returns, _ in chosen)
        return [(obs[:steps], returns[:steps], fee) for obs, returns, fee in chosen]


def direct_update(
    network: AssetTemporalTransformer,
    optimizer: torch.optim.Optimizer,
    episodes: list[Episode],
    max_grad_norm: float,
) -> float:
    """Take one gradient step on the mean Sharpe ratio of some episodes.

    Args:
        network: Student network.
        optimizer: Optimizer of the network.
        episodes: Episodes of equal length.
        max_grad_norm: Gradient clipping threshold.

    Returns:
        Mean Sharpe ratio of the policy on the episodes before the step.
    """
    device = next(network.parameters()).device
    observations, returns, fees = zip(*episodes, strict=True)
    weights = network.mean_action_sequence(
        torch.as_tensor(np.array(observations), dtype=torch.float32, device=device)
    )
    sharpe = episode_sharpe(
        weights,
        torch.as_tensor(np.array(returns), dtype=torch.float32, device=device),
        torch.tensor(fees, dtype=torch.float32, device=device).unsqueeze(1),
    ).mean()

    optimizer.zero_grad()
    (-sharpe / np.sqrt(252)).backward()
    nn.utils.clip_grad_norm_(network.parameters(), max_grad_norm)
    optimizer.step()
    return float(sharpe.detach())


class ReferenceMarket:
    """Fixed episodes of the base market that measure the student's skill.

    The student's Sharpe ratio in the markets chosen by the teacher rises when
    the teacher picks easier markets. On fixed episodes it only changes when the
    student changes. The episodes are recorded once, with an equal-weight
    portfolio, and replayed.
    """

    def __init__(
        self,
        market: MarketConfig,
        agents: list[AgentConfig],
        num_episodes: int = 8,
    ) -> None:
        """Record the reference episodes.

        The starting regimes match the long-run shares of the regimes.

        Args:
            market: Base market.
            agents: Agent population of the base market.
            num_episodes: Number of episodes.
        """
        self._fee_rate = market.fee_rate + HALF_SPREAD
        weights = np.full(market.num_assets + 1, 1.0 / (market.num_assets + 1))
        observations, returns = [], []
        quantiles = (np.arange(num_episodes) + 0.5) / num_episodes
        starts = np.searchsorted(np.cumsum(long_run_regimes(market)), quantiles)
        for i, start in enumerate(starts):
            episode_market = with_initial_regime(market, Regime(int(start)))
            obs, prices = record_episode(
                MultiAssetMarketEnv(
                    episode_market, agents, seed=REFERENCE_SEED_START + i
                ),
                lambda _: weights,
            )[:2]
            observations.append(obs[:-1])
            returns.append(prices[1:] / prices[:-1] - 1.0)
        self._observations = torch.tensor(np.array(observations), dtype=torch.float32)
        self._returns = torch.tensor(np.array(returns), dtype=torch.float32)
        shape = (*self._returns.shape[:2], market.num_assets + 1)
        equal = torch.full(shape, float(weights[0]))
        self.equal_weight = float(
            episode_sharpe(equal, self._returns, self._fee_rate).mean()
        )

    def score(self, network: AssetTemporalTransformer) -> float:
        """Mean Sharpe ratio of the current policy on the reference episodes."""
        device = next(network.parameters()).device
        was_training = network.training
        network.eval()
        with torch.no_grad():
            weights = network.mean_action_sequence(self._observations.to(device))
            sharpe = episode_sharpe(weights, self._returns.to(device), self._fee_rate)
        network.train(was_training)
        return float(sharpe.mean())


def record_episode(
    env: MultiAssetMarketEnv,
    policy: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> tuple[
    NDArray[np.float32], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """Let a policy trade one episode in the live market.

    Args:
        env: Market environment.
        policy: Maps an observation to target weights.

    Returns:
        Observations (steps, obs_dim), fundamental prices (steps, num_assets),
        actions (steps, num_assets + 1) and portfolio values (steps + 1).
    """
    obs, info = env.reset()
    observations, prices, actions = [], [], []
    values = [info["portfolio_value"]]
    done = False
    while not done:
        action = policy(obs)
        observations.append(obs.astype(np.float32))
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        prices.append(info["fundamental_prices"])
        values.append(info["portfolio_value"])
        done = terminated or truncated
    return np.array(observations), np.array(prices), np.array(actions), np.array(values)
