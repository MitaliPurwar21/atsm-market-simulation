"""Inner loop: Student PPO training in the market environment.

Orchestrates the student training cycle:
    1. Reset environment, initialize LSTM state to zeros
    2. Collect rollout (student acts, environment responds)
    3. Compute GAE advantages
    4. PPO update
    5. Log metrics
    6. Repeat

Source: PLAN Part 8, lines 707-714
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.agents.student.reward import RewardCalculator
from atsm.core.types import PPOConfig
from atsm.training.ppo import PPOAgent, RolloutBuffer

logger = logging.getLogger(__name__)


def train_student(
    env: Any,
    network: Any,
    config: PPOConfig | None = None,
    total_steps: int = 1_000_000,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Train the student agent via PPO in the market environment.

    This is the inner loop from the master plan. Collects rollouts,
    computes DSR rewards, and performs PPO updates.

    Args:
        env: A MultiAssetMarketEnv instance.
        network: Student network (AssetTemporalTransformer).
        config: PPO hyperparameters.
        total_steps: Maximum training steps.
        device: Torch device.
        seed: Random seed.

    Returns:
        Dict of training history:
            episode_returns: per-episode cumulative return
            episode_sharpes: per-episode Sharpe estimate
            episode_lengths: per-episode step count
            policy_losses: per-update policy loss
            value_losses: per-update value loss

    Source: PLAN Part 8, lines 707-714
    """
    if config is None:
        config = PPOConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agent = PPOAgent(network=network, config=config, device=device)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # Training history
    history: dict[str, list[float]] = {
        "episode_returns": [],
        "episode_sharpes": [],
        "episode_lengths": [],
        "policy_losses": [],
        "value_losses": [],
    }

    # Initialize episode
    obs_np, info = env.reset(seed=seed)
    lstm_state = network.init_lstm_state(batch_size=1, device=device)
    reward_calc = RewardCalculator(num_assets=env.config.num_assets)
    reward_calc.reset(initial_value=info["portfolio_value"])

    episode_return = 0.0
    episode_returns_list: list[float] = []  # returns within current episode
    episode_length = 0
    steps_done = 0

    while steps_done < total_steps:
        buffer = RolloutBuffer(
            buffer_size=config.rollout_length,
            obs_dim=obs_dim,
            action_dim=action_dim,
        )
        last_terminated = False

        # Collect one rollout
        for _ in range(config.rollout_length):
            obs_tensor = torch.tensor(
                obs_np, dtype=torch.float32, device=device
            ).unsqueeze(0)

            with torch.no_grad():
                action, log_prob, _, value, new_lstm_state = (
                    network.get_action_and_value(obs_tensor, lstm_state)
                )

            action_np = action.cpu().numpy().squeeze(0)
            next_obs, _env_reward, terminated, truncated, info = env.step(action_np)

            # Compute student reward using DSR module
            current_weights = action_np  # action IS the portfolio weights
            prev_value = reward_calc.prev_value  # capture before compute() overwrites
            reward, _reward_info = reward_calc.compute(
                portfolio_value=info["portfolio_value"],
                current_weights=current_weights,
            )

            episode_return += reward
            episode_length += 1
            episode_returns_list.append(
                (info["portfolio_value"] - prev_value)
                / max(prev_value, 1.0)
                if prev_value > 0
                else 0.0
            )

            buffer.add(
                obs=obs_np,
                action=action_np,
                log_prob=log_prob.item(),
                reward=reward,
                terminated=terminated,
                value=value.item(),
            )

            steps_done += 1
            last_terminated = terminated
            lstm_state = new_lstm_state

            if terminated or truncated:
                # Log episode metrics
                history["episode_returns"].append(episode_return)
                history["episode_lengths"].append(float(episode_length))

                # Estimate episode Sharpe
                if len(episode_returns_list) > 1:
                    ep_returns_arr = np.array(episode_returns_list)
                    mean_r = float(np.mean(ep_returns_arr))
                    std_r = float(np.std(ep_returns_arr, ddof=1))
                    sharpe = mean_r / max(std_r, 1e-8) * np.sqrt(252)
                else:
                    sharpe = 0.0
                history["episode_sharpes"].append(sharpe)

                if len(history["episode_returns"]) % 10 == 0:
                    recent = history["episode_returns"][-10:]
                    logger.info(
                        "Episode %d | steps=%d | avg_return=%.4f | sharpe=%.2f",
                        len(history["episode_returns"]),
                        steps_done,
                        np.mean(recent),
                        sharpe,
                    )

                # Reset for new episode
                obs_np, info = env.reset()
                lstm_state = network.init_lstm_state(batch_size=1, device=device)
                reward_calc.reset(initial_value=info["portfolio_value"])
                episode_return = 0.0
                episode_returns_list = []
                episode_length = 0
            else:
                obs_np = next_obs

        # Compute bootstrap value
        if last_terminated:
            last_value = 0.0
        else:
            with torch.no_grad():
                last_obs = torch.tensor(
                    obs_np, dtype=torch.float32, device=device
                ).unsqueeze(0)
                last_value = network.get_value(last_obs, lstm_state).item()

        buffer.compute_gae(
            last_value=last_value,
            last_terminated=last_terminated,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )

        # PPO update
        metrics = agent.update(buffer)
        history["policy_losses"].append(metrics["policy_loss"])
        history["value_losses"].append(metrics["value_loss"])

    return history
