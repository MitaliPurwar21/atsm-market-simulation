"""Tests for the direct gradient training of the student."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atsm.agents.student.constraints import project_weights
from atsm.agents.student.transformer import AssetTemporalTransformer
from atsm.core.types import MarketConfig, Regime
from atsm.training.direct import (
    RecentEpisodes,
    direct_update,
    episode_sharpe,
    feasible_weights,
    long_run_regimes,
    with_random_start,
)


@pytest.fixture()
def network() -> AssetTemporalTransformer:
    torch.manual_seed(0)
    return AssetTemporalTransformer(
        d_model=32, n_heads=2, n_layers=1, dim_ff=32, lstm_hidden=16, dropout=0.0
    )


def test_sharpe_matches_a_simple_backtest() -> None:
    """Limits, fees and Sharpe ratio agree with a direct calculation."""
    rng = np.random.default_rng(0)
    weights = rng.dirichlet(np.ones(6), size=50)
    returns = rng.normal(0.0, 0.01, size=(50, 5))
    fee = 0.001

    held = np.array([project_weights(w) for w in weights])[:, :5]
    trades = np.abs(np.diff(held, axis=0, prepend=np.zeros((1, 5)))).sum(axis=1)
    step = (held * returns).sum(axis=1) - fee * trades
    expected = step.mean() / step.std(ddof=1) * np.sqrt(252)

    result = episode_sharpe(
        torch.tensor(weights).unsqueeze(0), torch.tensor(returns).unsqueeze(0), fee
    )
    assert result.item() == pytest.approx(expected, rel=1e-4)


def test_limits_match_the_environment() -> None:
    """Training and environment apply the same portfolio limits."""
    rng = np.random.default_rng(0)
    for concentration in (0.1, 0.3, 1.0, 5.0):
        weights = rng.dirichlet(np.full(6, concentration), size=500) + 1e-6
        weights /= weights.sum(axis=1, keepdims=True)
        expected = np.array([project_weights(w) for w in weights])
        result = feasible_weights(torch.tensor(weights)).numpy()
        np.testing.assert_allclose(result, expected, atol=1e-4)


def test_sequence_matches_step_by_step(network: AssetTemporalTransformer) -> None:
    """The batched pass gives the actions taken in the live market."""
    network.eval()
    obs = torch.randn(2, 12, 769)
    with torch.no_grad():
        batched = network.mean_action_sequence(obs)
        for episode in range(2):
            state = network.init_lstm_state(1, torch.device("cpu"))
            for t in range(12):
                action, state = network.get_mean_action(obs[episode, t : t + 1], state)
                torch.testing.assert_close(
                    batched[episode, t], action[0], atol=1e-5, rtol=1e-4
                )


def test_updates_raise_the_sharpe_ratio(network: AssetTemporalTransformer) -> None:
    """The student moves to the asset with the higher return."""
    rng = np.random.default_rng(0)
    returns = rng.normal([0.002, -0.002, -0.002, -0.002, -0.002], 0.01, size=(60, 5))
    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    observations = rng.normal(size=(60, 769)).astype(np.float32)
    recent = RecentEpisodes()
    recent.add(observations, prices, 0.0005)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    scores = [
        direct_update(network, optimizer, recent.batch(), 0.5)
        for _ in range(40)
    ]
    assert scores[-1] > scores[0] + 1.0


def test_random_starts_follow_the_long_run_shares() -> None:
    """Starting regimes are drawn from the stationary distribution."""
    market = MarketConfig()
    shares = long_run_regimes(market)
    np.testing.assert_allclose(shares @ market.regime.transition_probs, shares)
    starts = [with_random_start(market, s).regime.initial for s in range(2000)]
    drawn = np.bincount([int(s) for s in starts], minlength=len(Regime)) / 2000
    np.testing.assert_allclose(drawn, shares, atol=0.04)


def test_hidden_portfolio_does_not_change_the_action() -> None:
    """The policy ignores its own cash share when told to."""
    torch.manual_seed(0)
    network = AssetTemporalTransformer(
        d_model=32,
        n_heads=2,
        n_layers=1,
        dim_ff=32,
        lstm_hidden=16,
        dropout=0.0,
        observe_portfolio=False,
    )
    obs = torch.rand(1, 769)
    other = obs.clone()
    other[0, 740 + 15 : 740 + 17] += 0.5
    with torch.no_grad():
        first, _ = network.get_mean_action(obs)
        second, _ = network.get_mean_action(other)
    torch.testing.assert_close(first, second)


def test_recent_episodes_keep_the_newest_and_drop_old_ones() -> None:
    """Every batch holds the newest episode; the store has a fixed size."""
    recent = RecentEpisodes(capacity=3, batch_size=4)
    for k in range(5):
        prices = np.array([[1.0], [2.0], [4.0]]) if k == 4 else np.ones((3, 1))
        recent.add(np.full((3, 2), k, dtype=np.float32), prices, 0.001 * k)
    batch = recent.batch()
    assert len(batch) == 4
    np.testing.assert_allclose(batch[0][1], [[1.0], [1.0]])
    assert all(obs.min() >= 2 for obs, _, _ in batch)


def test_a_weight_above_the_limit_can_be_reduced() -> None:
    """The gradient lowers a losing position above the limit, never raises it."""
    rng = np.random.default_rng(0)
    for drift, lowers in ((-0.002, True), (0.002, False)):
        weights = torch.zeros(1, 50, 6)
        weights[..., 0], weights[..., 5] = 0.5, 0.5
        weights.requires_grad_()
        returns = np.zeros((1, 50, 5))
        returns[..., 0] = rng.normal(drift, 0.001, size=50)
        returns[..., 1] = rng.normal(0.0, 0.001, size=50)
        (-episode_sharpe(weights, torch.tensor(returns), 0.0).sum()).backward()
        gradient = weights.grad[..., 0]
        assert (gradient >= 0).all()
        if lowers:
            assert gradient.sum() > 0
