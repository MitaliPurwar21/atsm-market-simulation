"""Behavioral cloning (imitation pre-training) for the student agent.

Expert strategy: Risk-Parity + Momentum blend
    w_rp_i = (1/sigma_i) / sum(1/sigma_j)         [inverse volatility]
    w_mom_i = softmax(ema_return_i)                [momentum allocation]
    w_expert = 0.6 * w_rp + 0.4 * w_mom           [blended]
    Cash override: if max(sigma) > 2*median(sigma), cash = 20%

Collects (observation, expert_weights) pairs from episodes, then trains
the student with MSE loss to output similar weights.

Source: PLAN Part 5, lines 487-496
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from atsm.core.constants import (
    EXPERT_CASH_OVERRIDE,
    EXPERT_MOMENTUM_WEIGHT,
    EXPERT_RISK_PARITY_WEIGHT,
    EXPERT_STRESS_VOL_MULTIPLIER,
)

logger = logging.getLogger(__name__)


def compute_expert_weights(
    prices: NDArray[np.float64],
    num_assets: int = 5,
    window: int = 50,
    ema_span: int = 20,
) -> NDArray[np.float64]:
    """Compute expert portfolio weights using Risk-Parity + Momentum.

    Args:
        prices: Price history, shape (history_len, num_assets).
            Must have at least window rows.
        num_assets: Number of tradeable assets.
        window: Lookback window for volatility estimation.
        ema_span: EMA span for momentum signal.

    Returns:
        Expert weights, shape (num_assets + 1,) including cash.

    Source: PLAN Part 5, lines 488-492
    """
    weights = np.zeros(num_assets + 1, dtype=np.float64)

    if len(prices) < window:
        # Not enough data — equal weight with high cash
        weights[:num_assets] = 0.15
        weights[num_assets] = 1.0 - 0.15 * num_assets
        return np.asarray(weights / weights.sum(), dtype=np.float64)

    # Compute per-asset volatility (std of log-returns)
    recent = prices[-window:]
    safe_prices = np.where(recent > 0, recent, 1.0)
    log_returns = np.diff(np.log(safe_prices), axis=0)
    sigmas = np.std(log_returns, axis=0)
    sigmas = np.maximum(sigmas, 1e-10)

    # Risk-Parity: inverse volatility weighting
    inv_sigma = 1.0 / sigmas
    w_rp = inv_sigma / inv_sigma.sum()

    # Momentum: EMA of returns -> softmax
    alpha = 2.0 / (ema_span + 1)
    ema_returns = np.zeros(num_assets, dtype=np.float64)
    for i in range(len(log_returns)):
        ema_returns = alpha * log_returns[i] + (1 - alpha) * ema_returns
    exp_returns = np.exp(ema_returns - ema_returns.max())
    w_mom = exp_returns / exp_returns.sum()

    # Blend: 0.6 risk-parity + 0.4 momentum
    w_blend = EXPERT_RISK_PARITY_WEIGHT * w_rp + EXPERT_MOMENTUM_WEIGHT * w_mom

    # Cash override: if max volatility > 2 * median, assign 20% to cash
    median_sigma = float(np.median(sigmas))
    if float(np.max(sigmas)) > EXPERT_STRESS_VOL_MULTIPLIER * median_sigma:
        cash_alloc = EXPERT_CASH_OVERRIDE
    else:
        cash_alloc = 0.05  # minimum cash

    stock_alloc = 1.0 - cash_alloc
    weights[:num_assets] = w_blend * stock_alloc
    weights[num_assets] = cash_alloc
    weights = weights / weights.sum()
    return np.asarray(weights, dtype=np.float64)


def collect_expert_data(
    env: Any,
    num_episodes: int = 100,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Collect (observation, expert_weights) pairs from episodes.

    Runs the environment with expert weights at each step and records
    the observations and what the expert chose.

    Args:
        env: A MultiAssetMarketEnv instance.
        num_episodes: Number of episodes to collect from.
        seed: Random seed.

    Returns:
        Tuple of (observations, expert_weights):
            observations: shape (N, obs_dim)
            expert_weights: shape (N, num_assets + 1)

    Source: PLAN Part 5, line 493
    """
    all_obs: list[NDArray[np.float64]] = []
    all_weights: list[NDArray[np.float64]] = []
    num_assets = env.config.num_assets

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        price_history: list[NDArray[np.float64]] = []

        for _step in range(env.config.episode_length):
            all_obs.append(obs.copy())

            fund_prices = info.get("fundamental_prices", np.ones(num_assets) * 100.0)
            price_history.append(fund_prices.copy())

            if len(price_history) >= 10:
                prices_array = np.array(price_history)
                expert_w = compute_expert_weights(prices_array, num_assets)
            else:
                expert_w = np.zeros(num_assets + 1, dtype=np.float64)
                expert_w[-1] = 1.0

            all_weights.append(expert_w)
            obs, _, terminated, truncated, info = env.step(expert_w)
            if terminated or truncated:
                break

        if (ep + 1) % 20 == 0:
            logger.info(
                "Collected %d/%d episodes (%d pairs)",
                ep + 1,
                num_episodes,
                len(all_obs),
            )

    observations = np.array(all_obs, dtype=np.float64)
    expert_weights = np.array(all_weights, dtype=np.float64)
    logger.info("Total expert data: %d pairs", len(observations))
    return observations, expert_weights


def train_behavioral_cloning(
    network: nn.Module,
    observations: NDArray[np.float64],
    expert_weights: NDArray[np.float64],
    lr: float = 1e-3,
    batch_size: int = 256,
    epochs: int = 50,
    val_split: float = 0.2,
    device: torch.device | None = None,
) -> list[dict[str, float]]:
    """Train the student to imitate expert weights via MSE loss.

    Args:
        network: Student network with forward() producing (logits, value, state).
        observations: Training observations, shape (N, obs_dim).
        expert_weights: Target weights, shape (N, num_assets + 1).
        lr: Learning rate (1e-3 for BC).
        batch_size: Mini-batch size.
        epochs: Number of training epochs.
        val_split: Fraction of data for validation (early stopping).
        device: Torch device.

    Returns:
        List of per-epoch metrics dicts (train_loss, val_loss).

    Source: PLAN Part 5, lines 493-496
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n = len(observations)
    n_val = int(n * val_split)
    n_train = n - n_val

    indices = np.arange(n)
    np.random.shuffle(indices)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    train_obs = torch.tensor(
        observations[train_idx], dtype=torch.float32, device=device
    )
    train_targets = torch.tensor(
        expert_weights[train_idx], dtype=torch.float32, device=device
    )
    val_obs = torch.tensor(observations[val_idx], dtype=torch.float32, device=device)
    val_targets = torch.tensor(
        expert_weights[val_idx], dtype=torch.float32, device=device
    )

    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    network.to(device)
    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        network.train()
        perm = torch.randperm(n_train, device=device)
        train_loss_sum = 0.0
        train_batches = 0

        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            idx = perm[start:end]
            batch_obs = train_obs[idx]
            batch_targets = train_targets[idx]

            optimizer.zero_grad()
            logits, _, _ = network(batch_obs)
            # Use the Dirichlet mean (concentration / sum) — same transform
            # PPO uses at inference (softplus + 1.0). Training with softmax
            # would misalign the BC warm start with the PPO distribution.
            concentration = torch.nn.functional.softplus(logits) + 1.0
            predicted_weights = concentration / concentration.sum(dim=-1, keepdim=True)
            loss = loss_fn(predicted_weights, batch_targets)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)

        network.eval()
        with torch.no_grad():
            val_logits, _, _ = network(val_obs)
            val_conc = torch.nn.functional.softplus(val_logits) + 1.0
            val_predicted = val_conc / val_conc.sum(dim=-1, keepdim=True)
            val_loss = loss_fn(val_predicted, val_targets).item()

        history.append({"train_loss": train_loss, "val_loss": val_loss})

        if epoch % 10 == 0:
            logger.info(
                "BC Epoch %d/%d: train=%.6f, val=%.6f",
                epoch + 1,
                epochs,
                train_loss,
                val_loss,
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break

    return history
