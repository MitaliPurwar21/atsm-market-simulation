"""Zoo agent RL training: upgrades rule-based agents to learned policies.

Trains zoo agents one-at-a-time via PPO, with all other agents frozen as
rule-based. This prevents the instability of training all agents simultaneously.

Training order (per PLAN Part 4, lines 344-378):
    1. Market Maker — learns optimal spread/inventory management
    2. Momentum — learns when to follow trends
    3. Mean Reversion — learns Z-score timing
    4. Manipulator — learns spoofing patterns

Each agent type has a specific reward function reflecting its economic role:
    - Market Maker: spread capture - inventory penalty
    - Momentum: directional PnL + trend-following bonus
    - Mean Reversion: PnL - holding time penalty
    - Manipulator: PnL + cancel-rate bonus (incentivizes spoofing)

Convergence criteria per agent type:
    - Market Maker: mean|inventory| < 0.5 * max_inventory AND fill rate > 30%
    - Momentum: trade freq within [0.5x, 2.0x] of rule-based
    - Mean Reversion: avg hold time < 200 steps
    - Manipulator: cancel rate > 40%

Source: PLAN Part 3-4, Phase 3 (Weeks 7-9)
"""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.agents.zoo.rl_wrapper import RLZooAgent, ZooRLNetwork
from atsm.core.constants import (
    MANIPULATOR_MIN_CANCEL_RATE,
    MEAN_REVERSION_MAX_HOLD_STEPS,
    MM_CONVERGENCE_FILL_RATE,
    MM_CONVERGENCE_INVENTORY_RATIO,
    MOMENTUM_FREQ_LOWER,
    MOMENTUM_FREQ_UPPER,
)
from atsm.core.types import (
    AgentConfig,
    AgentType,
    MarketMakerParams,
    PPOConfig,
    ZOO_OBS_DIM,
)
from atsm.training.ppo import PPOAgent, RolloutBuffer

logger = logging.getLogger(__name__)

# Agent types eligible for RL upgrade (noise and institutional stay rule-based)
RL_ELIGIBLE_TYPES: list[AgentType] = [
    AgentType.MARKET_MAKER,
    AgentType.MOMENTUM,
    AgentType.MEAN_REVERSION,
    AgentType.MANIPULATOR,
]


# ---------------------------------------------------------------------------
# Reward functions — one per agent type
# ---------------------------------------------------------------------------


def compute_zoo_reward(
    agent_type: AgentType,
    pnl_delta: float,
    inventory: float,
    max_inventory: float,
    fill_rate: float,
    cancel_rate: float,
    hold_time: float = 0.0,
    trend_signal: float = 0.0,
    position_sign: float = 0.0,
) -> float:
    """Compute the reward signal for a zoo agent based on its type.

    Each agent type has a distinct reward structure reflecting its
    economic role in the market:

    - Market Maker: spread capture - inventory risk penalty
    - Momentum: PnL + bonus when position aligns with trend
    - Mean Reversion: PnL - holding time penalty (encourages quick exit)
    - Manipulator: PnL + cancel-rate bonus (incentivizes spoofing pattern)

    Args:
        agent_type: Type of zoo agent.
        pnl_delta: Change in PnL this step.
        inventory: Current absolute inventory position.
        max_inventory: Maximum allowed inventory.
        fill_rate: Fraction of orders that were filled.
        cancel_rate: Fraction of orders that were cancelled.
        hold_time: How long the current position has been held (steps).
        trend_signal: EMA crossover signal strength (for momentum).
        position_sign: +1 if long, -1 if short, 0 if flat.

    Returns:
        Scalar reward for this step.

    Source: PLAN Part 4, lines 349-368
    """
    if agent_type == AgentType.MARKET_MAKER:
        # Reward: spread capture (PnL) - quadratic inventory penalty
        # High inventory = high risk → penalize to learn inventory management
        inventory_ratio = abs(inventory) / max(max_inventory, 1.0)
        inventory_penalty = 0.1 * inventory_ratio ** 2
        # Bonus for fill rate (reward providing liquidity)
        fill_bonus = 0.01 * fill_rate
        return pnl_delta - inventory_penalty + fill_bonus

    if agent_type == AgentType.MOMENTUM:
        # Reward: PnL + trend-alignment bonus
        # When position direction matches trend, give bonus
        alignment = position_sign * trend_signal
        trend_bonus = 0.05 * max(0.0, alignment)
        return pnl_delta + trend_bonus

    if agent_type == AgentType.MEAN_REVERSION:
        # Reward: PnL - holding time penalty
        # Encourages quick entry/exit rather than holding positions
        hold_penalty = 0.001 * max(0.0, hold_time - 20.0)  # penalty after 20 steps
        return pnl_delta - hold_penalty

    if agent_type == AgentType.MANIPULATOR:
        # Reward: PnL + cancel-rate bonus
        # Incentivizes the spoof-and-cancel pattern:
        # place large fake orders, then cancel them after price moves
        cancel_bonus = 0.02 * cancel_rate
        return pnl_delta + cancel_bonus

    return pnl_delta  # fallback


# ---------------------------------------------------------------------------
# Convergence checking
# ---------------------------------------------------------------------------


def check_convergence(
    agent_type: AgentType,
    metrics: dict[str, float],
) -> tuple[bool, str]:
    """Check if a zoo agent has converged based on type-specific criteria.

    Args:
        agent_type: Type of zoo agent.
        metrics: Rolling evaluation metrics including:
            mean_abs_inventory, max_inventory, fill_rate,
            trade_frequency_ratio, avg_hold_time, cancel_rate.

    Returns:
        Tuple of (converged: bool, reason: str).

    Source: PLAN Part 4, lines 349-368
    """
    if agent_type == AgentType.MARKET_MAKER:
        max_inv = metrics.get("max_inventory", 100.0)
        inv_ok = metrics.get("mean_abs_inventory", float("inf")) < (
            MM_CONVERGENCE_INVENTORY_RATIO * max_inv
        )
        fill_ok = metrics.get("fill_rate", 0.0) > MM_CONVERGENCE_FILL_RATE
        if inv_ok and fill_ok:
            return True, "MM converged: inventory and fill rate criteria met"
        return False, (
            f"MM not converged: inv_ratio={metrics.get('mean_abs_inventory', 0):.1f}/"
            f"{MM_CONVERGENCE_INVENTORY_RATIO * max_inv:.1f}, "
            f"fill={metrics.get('fill_rate', 0):.2f}/{MM_CONVERGENCE_FILL_RATE}"
        )

    if agent_type == AgentType.MOMENTUM:
        ratio = metrics.get("trade_frequency_ratio", 0.0)
        if MOMENTUM_FREQ_LOWER <= ratio <= MOMENTUM_FREQ_UPPER:
            return True, f"Momentum converged: trade freq ratio={ratio:.2f}"
        return False, f"Momentum not converged: trade freq ratio={ratio:.2f}"

    if agent_type == AgentType.MEAN_REVERSION:
        hold = metrics.get("avg_hold_time", float("inf"))
        if hold < MEAN_REVERSION_MAX_HOLD_STEPS:
            return True, f"MeanRev converged: avg hold={hold:.0f} steps"
        return False, f"MeanRev not converged: avg hold={hold:.0f} steps"

    if agent_type == AgentType.MANIPULATOR:
        cancel = metrics.get("cancel_rate", 0.0)
        if cancel > MANIPULATOR_MIN_CANCEL_RATE:
            return True, f"Manipulator converged: cancel rate={cancel:.2f}"
        return False, f"Manipulator not converged: cancel rate={cancel:.2f}"

    return False, "Unknown agent type"


# ---------------------------------------------------------------------------
# Single-agent training loop
# ---------------------------------------------------------------------------


class ZooEpisodeSimulator:
    """Simplified single-asset market simulator for zoo agent training.

    Provides a realistic training environment for zoo RL agents without
    requiring the full MultiAssetMarketEnv (which needs all agent types
    to be instantiated). Uses GBM price dynamics with an order book model
    that tracks fills, inventory, and PnL based on actual agent actions.

    When MultiAssetMarketEnv is available, use train_zoo_agent_with_env()
    instead for maximum realism.

    Attributes:
        rng: Random number generator.
        price: Current mid-price.
        price_history: Rolling price buffer.
        tick_size: Minimum price increment.
    """

    def __init__(
        self,
        initial_price: float = 100.0,
        tick_size: float = 0.01,
        drift: float = 0.0001,
        volatility: float = 0.002,
        seed: int = 42,
        agent_type: AgentType = AgentType.MARKET_MAKER,
    ) -> None:
        """Initialize the simulator.

        Args:
            initial_price: Starting mid-price.
            tick_size: Minimum price increment.
            drift: GBM drift per step.
            volatility: GBM volatility per step.
            seed: Random seed.
            agent_type: Type of agent being trained. Manipulator gets
                spoof tracking with 6-action support.
        """
        self.rng = np.random.default_rng(seed)
        self.price = initial_price
        self.tick_size = tick_size
        self._drift = drift
        self._volatility = volatility
        self._agent_type = agent_type
        self._price_history = np.full(50, initial_price, dtype=np.float64)
        self._volume_history = np.zeros(50, dtype=np.float64)
        self._return_history = np.zeros(28, dtype=np.float64)
        self._prev_price = initial_price
        self._step = 0
        self._orders_submitted = 0
        self._orders_filled = 0
        self._orders_cancelled = 0
        self._hold_start_step: int | None = None

        # Fix 1: Rolling windows for fill/cancel rates (replaces cumulative)
        self._recent_fills: deque[bool] = deque(maxlen=1000)
        self._recent_cancels: deque[bool] = deque(maxlen=1000)

        # Fix 2: Completed trade hold times for rolling average
        self._completed_hold_times: deque[float] = deque(maxlen=200)

        # Fix 3: Spoof tracking for manipulator
        self._spoof_count: int = 0

    def reset(self, initial_price: float = 100.0) -> None:
        """Reset for a new episode."""
        self.price = initial_price
        self._price_history[:] = initial_price
        self._volume_history[:] = 0.0
        self._return_history[:] = 0.0
        self._prev_price = initial_price
        self._step = 0
        self._orders_submitted = 0
        self._orders_filled = 0
        self._orders_cancelled = 0
        self._hold_start_step = None
        self._recent_fills.clear()
        self._recent_cancels.clear()
        self._completed_hold_times.clear()
        self._spoof_count = 0

    def step(
        self, agent: RLZooAgent,
    ) -> tuple[NDArray[np.float64], float, float, float, float, float, float, float]:
        """Simulate one step and return observation + metrics.

        Dynamics:
        1. Price follows GBM with realistic drift and volatility
        2. Agent's orders are simulated against the price move:
           - BUY filled if price drops (buy low)
           - SELL filled if price rises (sell high)
           - Fill probability depends on price-vs-order distance
        3. PnL = inventory * price_change (mark-to-market)
        4. For manipulator: SPOOF_BUY/SPOOF_SELL add fake orders,
           CANCEL_ALL cancels outstanding spoofs

        Args:
            agent: The RL zoo agent.

        Returns:
            Tuple of (obs, pnl_delta, inventory, fill_rate, cancel_rate,
            hold_time_avg, trend_signal, trade_frequency_ratio).
        """
        self._step += 1

        # GBM price update
        z = self.rng.standard_normal()
        self._prev_price = self.price
        self.price *= np.exp(
            (self._drift - 0.5 * self._volatility**2) + self._volatility * z
        )
        price_change = self.price - self._prev_price

        # Shift histories
        self._price_history = np.roll(self._price_history, -1)
        self._price_history[-1] = self.price
        self._return_history = np.roll(self._return_history, -1)
        self._return_history[-1] = price_change / max(self._prev_price, 1e-8)

        # Track previous inventory to detect position close
        prev_inventory = agent.inventory

        # Simulate fill based on agent's last action
        # Skip on first step when agent hasn't acted yet (no phantom orders)
        inv_change = 0.0
        if agent._last_action is not None:
            self._orders_submitted += 1
            action_np = agent._last_action.cpu().numpy().squeeze(0)
            action_type = int(action_np[0])
            squashed_price = float(action_np[1])
            offset_ticks = abs(squashed_price) * 5.0

            if action_type == 1:  # BUY
                # Fill more likely when price dropped (favorable for buyer)
                fill_prob = 0.3 + 0.4 * max(0, -price_change / max(self.price * 0.001, 1e-8))
                fill_prob = min(0.9, fill_prob) * (1.0 / (1.0 + offset_ticks * 0.1))
                if self.rng.random() < fill_prob:
                    inv_change = 5.0
                    self._orders_filled += 1
                    self._recent_fills.append(True)
                else:
                    self._recent_fills.append(False)
                self._recent_cancels.append(False)
            elif action_type == 2:  # SELL
                fill_prob = 0.3 + 0.4 * max(0, price_change / max(self.price * 0.001, 1e-8))
                fill_prob = min(0.9, fill_prob) * (1.0 / (1.0 + offset_ticks * 0.1))
                if self.rng.random() < fill_prob:
                    inv_change = -5.0
                    self._orders_filled += 1
                    self._recent_fills.append(True)
                else:
                    self._recent_fills.append(False)
                self._recent_cancels.append(False)
            elif action_type == 3:  # SPOOF_BUY (manipulator only)
                self._spoof_count += 1
                self._recent_fills.append(False)
                self._recent_cancels.append(False)
            elif action_type == 4:  # SPOOF_SELL (manipulator only)
                self._spoof_count += 1
                self._recent_fills.append(False)
                self._recent_cancels.append(False)
            elif action_type == 5:  # CANCEL_ALL (manipulator only)
                # Cancel all outstanding spoofs
                cancelled = self._spoof_count
                self._orders_cancelled += cancelled
                self._spoof_count = 0
                self._recent_fills.append(False)
                self._recent_cancels.append(cancelled > 0)
            else:
                # DO_NOTHING (action_type == 0)
                self._orders_cancelled += 1
                self._recent_fills.append(False)
                self._recent_cancels.append(True)

        agent.inventory += inv_change

        # Fix 2: Track hold time — record completed trades
        if abs(agent.inventory) > 0 and self._hold_start_step is None:
            self._hold_start_step = self._step
        elif abs(agent.inventory) == 0 and abs(prev_inventory) > 0:
            # Position just closed — record completed hold time
            if self._hold_start_step is not None:
                completed_hold = float(self._step - self._hold_start_step)
                self._completed_hold_times.append(completed_hold)
            self._hold_start_step = None
        elif abs(agent.inventory) == 0:
            self._hold_start_step = None

        # PnL from mark-to-market
        pnl_delta = agent.inventory * price_change * 0.01

        # Volume (simulated)
        volume = abs(inv_change) + self.rng.exponential(5.0)
        self._volume_history = np.roll(self._volume_history, -1)
        self._volume_history[-1] = volume

        # Build observation
        obs = np.zeros(ZOO_OBS_DIM, dtype=np.float64)
        spread = self.tick_size * self.rng.uniform(2, 8)
        # L2 book: 5 bid levels + 5 ask levels (price, qty interleaved)
        for i in range(5):
            obs[i * 2] = self.price - spread / 2 - i * self.tick_size
            obs[i * 2 + 1] = self.rng.exponential(10.0)
            obs[10 + i * 2] = self.price + spread / 2 + i * self.tick_size
            obs[10 + i * 2 + 1] = self.rng.exponential(10.0)
        obs[20:70] = self._price_history
        obs[70:120] = self._volume_history
        obs[120:148] = self._return_history

        # Regime one-hot (default bull)
        obs[148] = 1.0  # BULL

        # Fix 1: Metrics from rolling windows (not cumulative)
        fill_rate = sum(self._recent_fills) / max(len(self._recent_fills), 1)
        cancel_rate = sum(self._recent_cancels) / max(len(self._recent_cancels), 1)

        # Fix 2: Hold time from completed trades, not current snapshot
        hold_time_avg = (
            float(np.mean(self._completed_hold_times))
            if self._completed_hold_times
            else 0.0
        )

        trend_signal = float(np.mean(self._return_history[-10:])) / max(self._volatility, 1e-8)
        position_sign = float(np.sign(agent.inventory))

        # Fix 5: trade_frequency_ratio from rolling window
        baseline_trade_rate = 0.30  # rule-based agents fill ~30% of the time
        trade_count = sum(1 for f in self._recent_fills if f)
        actual_trade_rate = trade_count / max(len(self._recent_fills), 1)
        trade_frequency_ratio = actual_trade_rate / baseline_trade_rate

        return (
            obs, pnl_delta, agent.inventory, fill_rate, cancel_rate,
            hold_time_avg, trend_signal, trade_frequency_ratio,
        )


def train_zoo_agent(
    agent_type: AgentType,
    config: AgentConfig,
    ppo_config: PPOConfig | None = None,
    total_steps: int = 500_000,
    max_steps: int = 600_000,
    eval_interval: int = 50_000,
    eval_window: int = 50,
    device: torch.device | None = None,
    seed: int = 42,
) -> tuple[ZooRLNetwork, dict[str, list[float]]]:
    """Train a single zoo agent type via PPO.

    Uses a synthetic training environment where the agent interacts with
    simulated price dynamics and receives type-specific rewards. In
    production, this would use the full MultiAssetMarketEnv with other
    agents frozen.

    Args:
        agent_type: Which agent type to train.
        config: Agent configuration.
        ppo_config: PPO hyperparameters.
        total_steps: Target training steps.
        max_steps: Maximum steps before stopping regardless.
        eval_interval: Steps between convergence checks.
        eval_window: Number of episodes for rolling evaluation.
        device: Torch device.
        seed: Random seed.

    Returns:
        Tuple of (trained_network, training_history).

    Source: PLAN Part 4, lines 344-378
    """
    if ppo_config is None:
        ppo_config = PPOConfig(
            lr=3e-4,
            clip_eps=0.2,
            entropy_coeff=0.01,
            num_minibatches=4,
            update_epochs=4,
            rollout_length=1024,
            gamma=0.99,
            gae_lambda=0.95,
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create network and PPO agent
    # Manipulator gets 6 action types (adds SPOOF_BUY, SPOOF_SELL, CANCEL_ALL)
    action_types = 6 if agent_type == AgentType.MANIPULATOR else 3
    network = ZooRLNetwork(
        obs_dim=ZOO_OBS_DIM, hidden_dim=128, action_types=action_types,
    ).to(device)
    ppo_agent = PPOAgent(network, ppo_config, device)

    # Create the RL zoo agent wrapper for interaction
    agent = RLZooAgent(
        agent_id=0,
        agent_type=agent_type,
        config=config,
        seed=seed,
        network=network,
        device=device,
    )

    # Rollout buffer
    buffer = RolloutBuffer(
        buffer_size=ppo_config.rollout_length,
        obs_dim=ZOO_OBS_DIM,
        action_dim=3,  # action_type + squashed_price + squashed_size
    )

    # Create simulator with realistic dynamics
    sim = ZooEpisodeSimulator(
        initial_price=100.0,
        tick_size=0.01,
        drift=0.0001,
        volatility=0.002,
        seed=seed,
        agent_type=agent_type,
    )

    # Training history
    history: dict[str, list[float]] = {
        "reward": [],
        "pnl": [],
    }

    converged = False
    steps_done = 0
    max_inv = 100.0
    if isinstance(config.params, MarketMakerParams):
        max_inv = float(config.params.max_inventory)

    # Rolling metrics for convergence
    recent_rewards: list[float] = []
    recent_inventories: list[float] = []
    recent_fill_rates: list[float] = []
    recent_cancel_rates: list[float] = []

    logger.info(
        "Training zoo agent %s for up to %d steps (target %d)",
        agent_type.value, max_steps, total_steps,
    )

    agent.reset()
    sim.reset()

    # Reset episode every 1000 steps to prevent price drift
    episode_length = 1000

    while steps_done < max_steps and not converged:
        if steps_done > 0 and steps_done % episode_length == 0:
            agent.reset()
            sim.reset()

        # Get environment step from simulator
        (
            obs, pnl_delta, inventory, fill_rate, cancel_rate,
            hold_time_avg, trend_signal, trade_frequency_ratio,
        ) = sim.step(agent)

        # Agent observes and acts
        agent.observe(obs)
        agent.act()

        # Compute type-specific reward
        reward = compute_zoo_reward(
            agent_type=agent_type,
            pnl_delta=pnl_delta,
            inventory=inventory,
            max_inventory=max_inv,
            fill_rate=fill_rate,
            cancel_rate=cancel_rate,
            hold_time=hold_time_avg,
            trend_signal=trend_signal,
            position_sign=float(np.sign(inventory)),
        )

        # Store in buffer (using the POST-squash action from the agent)
        if agent._last_obs is not None and agent._last_action is not None:
            buffer.add(
                obs=agent._last_obs,
                action=agent._last_action.cpu().numpy().squeeze(0),
                log_prob=agent._last_log_prob,
                reward=reward,
                terminated=False,
                value=agent._last_value,
            )

        steps_done += 1
        history["reward"].append(reward)
        history["pnl"].append(pnl_delta)
        recent_rewards.append(reward)
        recent_inventories.append(abs(inventory))
        recent_fill_rates.append(fill_rate)
        recent_cancel_rates.append(cancel_rate)

        # Keep rolling windows bounded
        if len(recent_rewards) > eval_window * 10:
            recent_rewards = recent_rewards[-eval_window * 10:]
            recent_inventories = recent_inventories[-eval_window * 10:]
            recent_fill_rates = recent_fill_rates[-eval_window * 10:]
            recent_cancel_rates = recent_cancel_rates[-eval_window * 10:]

        # PPO update when buffer full
        if buffer.ptr >= ppo_config.rollout_length:
            with torch.no_grad():
                last_obs = torch.tensor(
                    obs, dtype=torch.float32, device=device
                ).unsqueeze(0)
                last_value = network.get_value(last_obs).item()

            buffer.compute_gae(
                last_value=last_value,
                last_terminated=False,
                gamma=ppo_config.gamma,
                gae_lambda=ppo_config.gae_lambda,
            )
            ppo_agent.update(buffer)
            buffer.reset()

        # Convergence check at every eval_interval (no minimum gate)
        if steps_done % eval_interval == 0 and steps_done > 0:
            eval_metrics = {
                "mean_abs_inventory": float(np.mean(recent_inventories[-eval_window:])),
                "max_inventory": max_inv,
                "fill_rate": float(np.mean(recent_fill_rates[-eval_window:])),
                "trade_frequency_ratio": trade_frequency_ratio,
                "avg_hold_time": hold_time_avg,
                "cancel_rate": float(np.mean(recent_cancel_rates[-eval_window:])),
            }
            converged, reason = check_convergence(agent_type, eval_metrics)
            logger.info(
                "Zoo %s at %d/%d steps: %s | mean_reward=%.4f",
                agent_type.value, steps_done, max_steps, reason,
                float(np.mean(recent_rewards[-eval_window:])),
            )

    if not converged:
        logger.warning(
            "Zoo agent %s did not converge after %d steps — "
            "using RL policy as-is",
            agent_type.value, steps_done,
        )

    logger.info("Zoo %s training complete: %d steps, converged=%s",
                agent_type.value, steps_done, converged)

    return network, history


def train_all_zoo_agents(
    agent_configs: list[AgentConfig],
    ppo_config: PPOConfig | None = None,
    total_steps: int = 500_000,
    max_steps: int = 600_000,
    eval_interval: int = 50_000,
    eval_window: int = 50,
    device: torch.device | None = None,
    seed: int = 42,
    checkpoint_dir: Path | str | None = None,
) -> dict[AgentType, ZooRLNetwork]:
    """Train all RL-eligible zoo agents sequentially.

    Trains one agent type at a time: market maker first, then momentum,
    then mean reversion, then manipulator. Noise and institutional
    agents stay rule-based.

    Args:
        agent_configs: List of agent configurations.
        ppo_config: PPO hyperparameters for zoo training.
        total_steps: Target steps per agent type.
        max_steps: Maximum steps per agent type.
        eval_interval: Steps between convergence checks.
        eval_window: Rolling evaluation window.
        device: Torch device.
        seed: Random seed.
        checkpoint_dir: If provided, save checkpoints incrementally after
            each agent type finishes training (survives preemption).

    Returns:
        Dict mapping AgentType to trained ZooRLNetwork for each
        rl_enabled agent type.

    Source: PLAN Part 3-4, Phase 3
    """
    trained_networks: dict[AgentType, ZooRLNetwork] = {}

    for config in agent_configs:
        if not config.rl_enabled:
            continue
        if config.agent_type not in RL_ELIGIBLE_TYPES:
            logger.warning(
                "Agent type %s is not eligible for RL upgrade — skipping",
                config.agent_type.value,
            )
            continue

        logger.info(
            "=== Training zoo agent: %s (count=%d) ===",
            config.agent_type.value, config.count,
        )

        network, history = train_zoo_agent(
            agent_type=config.agent_type,
            config=config,
            ppo_config=ppo_config,
            total_steps=total_steps,
            max_steps=max_steps,
            eval_interval=eval_interval,
            eval_window=eval_window,
            device=device,
            seed=seed,
        )

        trained_networks[config.agent_type] = network

        # Fix 4: Save incrementally so preemption doesn't lose progress
        if checkpoint_dir is not None:
            save_zoo_checkpoints(trained_networks, checkpoint_dir)

        seed += 1000  # offset seed for next agent type

    logger.info(
        "Zoo training complete: %d agent types upgraded to RL",
        len(trained_networks),
    )
    return trained_networks


# ---------------------------------------------------------------------------
# Checkpoint save/load
# ---------------------------------------------------------------------------


def save_zoo_checkpoints(
    networks: dict[AgentType, ZooRLNetwork],
    path: Path | str,
) -> None:
    """Save trained zoo networks to individual .pt files.

    Args:
        networks: Dict mapping AgentType to trained ZooRLNetwork.
        path: Directory to save checkpoint files into.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for agent_type, network in networks.items():
        torch.save(network.state_dict(), path / f"{agent_type.value}.pt")
    logger.info("Saved %d zoo checkpoints to %s", len(networks), path)


def load_zoo_checkpoints(
    path: Path | str,
    device: torch.device | None = None,
) -> dict[AgentType, ZooRLNetwork]:
    """Load trained zoo networks from .pt files.

    Args:
        path: Directory containing {agent_type}.pt files.
        device: Torch device to load onto. Defaults to CPU.

    Returns:
        Dict mapping AgentType to loaded ZooRLNetwork instances.
    """
    path = Path(path)
    if device is None:
        device = torch.device("cpu")

    networks: dict[AgentType, ZooRLNetwork] = {}
    for agent_type in AgentType:
        ckpt_file = path / f"{agent_type.value}.pt"
        if ckpt_file.exists():
            action_types = 6 if agent_type == AgentType.MANIPULATOR else 3
            network = ZooRLNetwork(
                obs_dim=ZOO_OBS_DIM, hidden_dim=128, action_types=action_types,
            )
            network.load_state_dict(
                torch.load(ckpt_file, map_location=device, weights_only=True)
            )
            network.to(device)
            networks[agent_type] = network
            logger.debug("Loaded zoo checkpoint for %s", agent_type.value)

    logger.info("Loaded %d zoo checkpoints from %s", len(networks), path)
    return networks
