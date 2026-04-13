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
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.agents.zoo.rl_wrapper import MarketMakerRLNetwork, RLZooAgent, ZooRLNetwork
from atsm.core.constants import (
    MANIPULATOR_MIN_CANCEL_RATE,
    MEAN_REVERSION_MAX_HOLD_STEPS,
    MM_CONVERGENCE_FILL_RATE,
    MM_CONVERGENCE_INVENTORY_RATIO,
    MOMENTUM_FREQ_LOWER,
    MOMENTUM_FREQ_UPPER,
)
from atsm.core.types import (
    ZOO_OBS_DIM,
    AgentConfig,
    AgentType,
    MarketMakerParams,
    PPOConfig,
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
    price_offset: float = 0.0,
    did_cancel_with_spoofs: bool = False,
    did_spoof: bool = False,
) -> float:
    """Compute the reward signal for a zoo agent based on its type.

    Each agent type has a distinct reward structure reflecting its
    economic role in the market. This scalar version matches the
    vectorized reward in VectorizedZooSimulator.step().

    - Market Maker: spread_income (offset * fill_rate * 0.20) - 0.30 * inv_ratio
    - Momentum: PnL + 0.10 * max(0, position_sign * trend_signal)
    - Mean Reversion: PnL - holding time penalty (encourages quick exit)
    - Manipulator: PnL + 0.50 * cancel_rate (incentivizes spoofing pattern)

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
        price_offset: Average price offset in ticks (for MM tight-quote bonus).

    Returns:
        Scalar reward for this step.

    Source: PLAN Part 4, lines 349-368
    """
    if agent_type == AgentType.MARKET_MAKER:
        # Spread capture: earn price_offset * fill_rate (proportional to half-spread
        # earned per fill). With exponential fill decay in the vectorized sim,
        # this objective peaks at ~2 ticks — balancing fill frequency vs spread size.
        inventory_ratio = abs(inventory) / max(max_inventory, 1.0)
        spread_income = price_offset * fill_rate * 0.20
        # Linear inventory penalty: gentler than quadratic, doesn't dominate at
        # moderate inventory levels so spread_income can drive the gradient
        inventory_penalty = 0.30 * inventory_ratio
        return spread_income - inventory_penalty

    if agent_type == AgentType.MOMENTUM:
        # Reward: PnL + trend-alignment bonus (2× strength vs previous 0.05)
        # Stronger signal needed because market-order fills align with trend,
        # making the held-position bonus the key learning gradient
        alignment = position_sign * trend_signal
        trend_bonus = 0.10 * max(0.0, alignment)
        return pnl_delta + trend_bonus

    if agent_type == AgentType.MEAN_REVERSION:
        # Reward: PnL - holding time penalty
        # Encourages quick entry/exit rather than holding positions
        hold_penalty = 0.001 * max(0.0, hold_time - 20.0)  # penalty after 20 steps
        return pnl_delta - hold_penalty

    if agent_type == AgentType.MANIPULATOR:
        # Per-step immediate reward matching vectorized path.
        cancel_reward = 0.50 if did_cancel_with_spoofs else 0.0
        spoof_reward = 0.05 if did_spoof else 0.0
        return pnl_delta + cancel_reward + spoof_reward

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
        inv = metrics.get("mean_abs_inventory", float("inf"))
        max_inv = metrics.get("max_inventory", 100.0)
        hold_ok = hold < MEAN_REVERSION_MAX_HOLD_STEPS
        # Must also maintain balanced inventory (not one-directional)
        inv_ok = inv < 0.5 * max_inv
        if hold_ok and inv_ok:
            return True, f"MeanRev converged: avg hold={hold:.0f} steps, inv={inv:.1f}"
        reasons = []
        if not hold_ok:
            reasons.append(f"avg hold={hold:.0f} steps")
        if not inv_ok:
            reasons.append(f"inv={inv:.1f}/{0.5 * max_inv:.1f}")
        return False, f"MeanRev not converged: {', '.join(reasons)}"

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
        self._current_drift = drift  # randomized on reset()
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
        """Reset for a new episode.

        Randomizes drift direction (+drift or -drift) each episode
        to prevent PPO from exploiting a fixed upward bias.
        """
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
        # Randomize drift direction per episode
        self._current_drift = self._drift * (2 * self.rng.integers(0, 2) - 1)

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

        # GBM price update (uses randomized drift)
        z = self.rng.standard_normal()
        self._prev_price = self.price
        self.price *= np.exp(
            (self._current_drift - 0.5 * self._volatility**2) + self._volatility * z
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

        # Inventory feature (normalized to [-1, 1])
        max_inv = 100.0  # default max inventory for normalization
        obs[155] = agent.inventory / max(max_inv, 1.0)
        # Spoof count feature (normalized) — mirrors GPU path
        obs[156] = self._spoof_count / 10.0

        # Fix 1: Metrics from rolling windows (not cumulative)
        fill_rate = sum(self._recent_fills) / max(len(self._recent_fills), 1)
        cancel_rate = sum(self._recent_cancels) / max(len(self._recent_cancels), 1)

        # Current open-position hold time (matches GPU per_env_hold).
        # Used for per-step reward shaping. The convergence metric uses
        # the rolling average of _completed_hold_times separately.
        current_hold_time = (
            float(self._step - self._hold_start_step)
            if self._hold_start_step is not None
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
            current_hold_time, trend_signal, trade_frequency_ratio,
        )


class VectorizedZooSimulator:
    """Batched GPU simulator for zoo agent training.

    Runs N parallel environments on GPU. All state is torch.Tensor.
    Eliminates CPU<->GPU transfers that caused <20% GPU utilization
    on NYU HPC A100 nodes.

    Attributes:
        batch_size: Number of parallel environments.
        prices: Current mid-prices for all envs.
        inventories: Current inventory per env.
        step_count: Global step counter.
    """

    def __init__(
        self,
        batch_size: int = 1024,
        initial_price: float = 100.0,
        tick_size: float = 0.01,
        drift: float = 0.0001,
        volatility: float = 0.002,
        device: torch.device | None = None,
        seed: int = 42,
    ) -> None:
        """Initialize the vectorized simulator.

        Args:
            batch_size: Number of parallel environments.
            initial_price: Starting mid-price for all envs.
            tick_size: Minimum price increment.
            drift: GBM drift per step.
            volatility: GBM volatility per step.
            device: Torch device (should be CUDA for performance).
            seed: Random seed for reproducibility.
        """
        self.batch_size = batch_size
        self.initial_price = initial_price
        self.tick_size = tick_size
        self.drift = drift
        self.vol = volatility
        self.device = device or torch.device("cpu")
        self.seed = seed
        self._max_inventory: float = 100.0  # default, updated by step() caller
        self._current_drift: float = drift  # randomized on reset()

        # Set torch generator for reproducibility
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(seed)

        # State tensors — all on device
        self.prices = torch.full(
            (batch_size,), initial_price, device=self.device, dtype=torch.float32,
        )
        self.prev_prices = self.prices.clone()
        self.price_history = torch.full(
            (batch_size, 50), initial_price, device=self.device, dtype=torch.float32,
        )
        self.volume_history = torch.zeros(
            batch_size, 50, device=self.device, dtype=torch.float32,
        )
        self.return_history = torch.zeros(
            batch_size, 28, device=self.device, dtype=torch.float32,
        )
        self.inventories = torch.zeros(
            batch_size, device=self.device, dtype=torch.float32,
        )
        self.step_count: int = 0

        # Spoof tracking for manipulator
        self.spoof_counts = torch.zeros(
            batch_size, device=self.device, dtype=torch.float32,
        )

        # Rolling fill/cancel ring buffers
        self.recent_fills = torch.zeros(
            batch_size, 1000, device=self.device, dtype=torch.float32,
        )
        self.recent_cancels = torch.zeros(
            batch_size, 1000, device=self.device, dtype=torch.float32,
        )
        self.ring_ptr: int = 0

        # Hold time tracking
        self.hold_start_steps = torch.full(
            (batch_size,), -1.0, device=self.device, dtype=torch.float32,
        )
        self.completed_hold_times: list[float] = []

    def reset(self) -> None:
        """Reset all batch_size environments.

        Randomizes drift direction (+drift or -drift) each episode
        to prevent PPO from exploiting a fixed upward bias.
        """
        self.prices.fill_(self.initial_price)
        self.prev_prices.fill_(self.initial_price)
        self.price_history.fill_(self.initial_price)
        self.volume_history.zero_()
        self.return_history.zero_()
        self.inventories.zero_()
        self.step_count = 0
        self.spoof_counts.zero_()
        self.recent_fills.zero_()
        self.recent_cancels.zero_()
        self.ring_ptr = 0
        self.hold_start_steps.fill_(-1.0)
        self.completed_hold_times.clear()
        # Randomize drift direction per episode.
        # Use torch.rand (supports CUDA generator) instead of torch.randint (CPU only).
        self._current_drift = self.drift * (
            1.0 if torch.rand(1, device=self.device, generator=self._gen).item() > 0.5 else -1.0
        )

    def get_initial_obs(self) -> torch.Tensor:
        """Build the initial observation tensor for all envs.

        Returns:
            Observation tensor of shape (batch_size, ZOO_OBS_DIM).
        """
        obs = torch.zeros(
            self.batch_size, ZOO_OBS_DIM, device=self.device, dtype=torch.float32,
        )
        spread = self.tick_size * (
            2.0 + 6.0 * torch.rand(
                self.batch_size, device=self.device, generator=self._gen,
            )
        )
        for i in range(5):
            obs[:, i * 2] = self.prices - spread / 2 - i * self.tick_size
            obs[:, i * 2 + 1] = torch.abs(
                torch.randn(self.batch_size, device=self.device, generator=self._gen)
            ) * 10
            obs[:, 10 + i * 2] = self.prices + spread / 2 + i * self.tick_size
            obs[:, 10 + i * 2 + 1] = torch.abs(
                torch.randn(self.batch_size, device=self.device, generator=self._gen)
            ) * 10
        obs[:, 20:70] = self.price_history
        obs[:, 70:120] = self.volume_history
        obs[:, 120:148] = self.return_history
        obs[:, 148] = 1.0  # BULL regime
        # Dims 151-154: opponent features — zeros in simulator, populated in
        # real MultiAssetMarketEnv. Agents learn to ignore these during training
        # and use them as bonus signal during deployment.
        # Inventory feature (normalized to [-1, 1])
        obs[:, 155] = self.inventories / max(self._max_inventory, 1.0)
        return obs

    def step(
        self,
        actions: torch.Tensor,
        agent_type: AgentType,
        max_inventory: float = 100.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step all environments in parallel using tensor operations.

        Args:
            actions: Action tensor. For MM: (batch_size, 4) with
                [bid_offset, ask_offset, bid_size, ask_size].
                For others: (batch_size, 3) with
                [action_type, squashed_price, squashed_size].
                For manipulator: action_type in {0,1,2,3,4,5}.
            agent_type: Which agent type (affects fill/spoof logic).
            max_inventory: Maximum inventory for reward scaling.

        Returns:
            obs: (batch_size, ZOO_OBS_DIM) observations for all envs.
            rewards: (batch_size,) per-env rewards.
            metrics: dict of tensors with fill_rate, cancel_rate, etc.
        """
        self.step_count += 1
        self._max_inventory = max_inventory

        # --- 1. GBM price update (vectorized, uses randomized drift) ---
        z = torch.randn(
            self.batch_size, device=self.device, generator=self._gen,
        )
        self.prev_prices = self.prices.clone()
        self.prices = self.prices * torch.exp(
            (self._current_drift - 0.5 * self.vol ** 2) + self.vol * z
        )
        price_change = self.prices - self.prev_prices

        # --- 2. Decode actions ---
        # Track previous inventory for hold time
        prev_inv = self.inventories.clone()

        # --- 3. Fill simulation (vectorized) ---
        if agent_type == AgentType.MARKET_MAKER:
            # MM dual-sided: actions = [bid_offset, ask_offset, bid_size, ask_size]
            # Both bid and ask are always placed simultaneously
            bid_offset_ticks = torch.abs(actions[:, 0]) * 5.0
            ask_offset_ticks = torch.abs(actions[:, 1]) * 5.0
            bid_size_frac = torch.clamp(actions[:, 2], min=0.1, max=1.0)
            ask_size_frac = torch.clamp(actions[:, 3], min=0.1, max=1.0)

            # Exponential fill decay: fill_prob = 0.5 * exp(-0.5 * offset_ticks)
            # With inventory-mean-reversion: when long, ask fills boosted and
            # bid fills reduced (and vice versa when short). This pushes
            # inventory toward zero, matching real MM behavior where MMs shade
            # quotes against their position. Without this skew, inventory
            # random-walks as sqrt(T) and the penalty dominates spread income
            # at every possible offset (mathematically proven negative reward).
            # skew=0.01 gives E[|inv|]≈11, fill_rate≈0.335, net_reward≈+0.114.
            inv_skew = 0.01 * self.inventories  # (B,) positive when long
            bid_fill_prob = torch.clamp(
                0.50 * torch.exp(-0.50 * bid_offset_ticks) * (1 - inv_skew),
                min=0.01, max=0.70,
            )
            bid_rand = torch.rand(self.batch_size, device=self.device, generator=self._gen)
            filled_bid = bid_rand < bid_fill_prob

            ask_fill_prob = torch.clamp(
                0.50 * torch.exp(-0.50 * ask_offset_ticks) * (1 + inv_skew),
                min=0.01, max=0.70,
            )
            ask_rand = torch.rand(self.batch_size, device=self.device, generator=self._gen)
            filled_ask = ask_rand < ask_fill_prob

            # Inventory change: bid fills add, ask fills subtract
            self.inventories = (
                self.inventories
                + filled_bid.float() * 5.0 * bid_size_frac
                - filled_ask.float() * 5.0 * ask_size_frac
            )

            # Ring buffers: record fills (either side)
            self.recent_fills[:, self.ring_ptr] = (filled_bid | filled_ask).float()
            self.recent_cancels[:, self.ring_ptr] = 0.0

            # For reward calculation below
            filled_buy = filled_bid
            filled_sell = filled_ask
            offset_ticks = (bid_offset_ticks + ask_offset_ticks) / 2.0
        else:
            action_types = actions[:, 0].long()

            buy_mask = (action_types == 1)
            sell_mask = (action_types == 2)
            spoof_mask = (action_types == 3) | (action_types == 4)
            cancel_mask = (action_types == 5)
            nothing_mask = (action_types == 0)

            # Price offset from agent's action affects fill probability:
            # Orders close to mid (small offset) fill easily, far orders rarely fill.
            # offset_ticks = |action[1]| * 5.0 (maps tanh output to 0-5 tick range)
            offset_ticks = torch.abs(actions[:, 1]) * 5.0
            offset_penalty = 1.0 / (1.0 + offset_ticks * 0.3)  # steeper decay than before

            if agent_type == AgentType.MOMENTUM:
                # Market-order semantics: momentum traders chase trends with
                # aggressive orders that fill immediately at the best available
                # price. Fill probability is symmetric (no adverse selection) —
                # unlike passive limit orders which fill best on adverse moves.
                buy_fill_prob = torch.clamp(0.50 * offset_penalty, min=0.01, max=0.70)
                sell_fill_prob = torch.clamp(0.50 * offset_penalty, min=0.01, max=0.70)
            else:
                # Limit-order semantics for MR / Manipulator:
                # BUY fills best when price drops (your bid gets hit),
                # SELL fills best when price rises (your ask gets lifted).
                buy_fill_prob = (0.25 + 0.25 * torch.clamp(
                    -price_change / (self.prices * 0.001 + 1e-8), min=0.0,
                )) * offset_penalty
                buy_fill_prob = torch.clamp(buy_fill_prob, min=0.01, max=0.7)
                sell_fill_prob = (0.25 + 0.25 * torch.clamp(
                    price_change / (self.prices * 0.001 + 1e-8), min=0.0,
                )) * offset_penalty
                sell_fill_prob = torch.clamp(sell_fill_prob, min=0.01, max=0.7)

            buy_rand = torch.rand(
                self.batch_size, device=self.device, generator=self._gen,
            )
            filled_buy = (buy_rand < buy_fill_prob) & buy_mask

            sell_rand = torch.rand(
                self.batch_size, device=self.device, generator=self._gen,
            )
            filled_sell = (sell_rand < sell_fill_prob) & sell_mask

            # Update inventory
            self.inventories = (
                self.inventories
                + filled_buy.float() * 5.0
                - filled_sell.float() * 5.0
            )

            # Spoof tracking (manipulator only)
            self.spoof_counts = self.spoof_counts + spoof_mask.float()

            # Cancel: record cancels in ring buffer, reset spoof count
            cancel_with_spoofs = cancel_mask & (self.spoof_counts > 0)
            self.recent_cancels[:, self.ring_ptr] = cancel_with_spoofs.float()
            # Reset spoof count on cancel
            self.spoof_counts = self.spoof_counts * (~cancel_mask).float()

            # --- 4. Update ring buffers ---
            self.recent_fills[:, self.ring_ptr] = (
                filled_buy | filled_sell
            ).float()

            # DO_NOTHING is neither a fill nor a cancel — leave the ring buffer
            # at its default 0 for that slot. (Previously this inflated
            # cancel_rate for non-manipulator agents and corrupted convergence.)

        self.ring_ptr = (self.ring_ptr + 1) % 1000

        # --- 5. Hold time tracking ---
        # Position just opened
        just_opened = (torch.abs(self.inventories) > 0) & (self.hold_start_steps < 0)
        self.hold_start_steps = torch.where(
            just_opened,
            torch.tensor(float(self.step_count), device=self.device),
            self.hold_start_steps,
        )
        # Position just closed
        just_closed = (torch.abs(self.inventories) == 0) & (torch.abs(prev_inv) > 0)
        if just_closed.any():
            closed_holds = (
                float(self.step_count) - self.hold_start_steps[just_closed]
            )
            # Move completed holds to CPU list (small, infrequent)
            self.completed_hold_times.extend(closed_holds.cpu().tolist())
            # Cap list size
            if len(self.completed_hold_times) > 2000:
                self.completed_hold_times = self.completed_hold_times[-2000:]

        # Reset hold start for closed positions
        self.hold_start_steps = torch.where(
            torch.abs(self.inventories) == 0,
            torch.tensor(-1.0, device=self.device),
            self.hold_start_steps,
        )

        # --- 6. PnL and rewards (vectorized) ---
        pnl = self.inventories * price_change * 0.01

        # Compute valid steps for fill/cancel rate
        valid_steps = torch.tensor(
            float(min(self.step_count, 1000)), device=self.device,
        )
        fill_rate = self.recent_fills.sum(dim=1) / torch.clamp(valid_steps, min=1.0)
        cancel_rate = self.recent_cancels.sum(dim=1) / torch.clamp(valid_steps, min=1.0)

        # Type-specific reward (vectorized version of compute_zoo_reward)
        if agent_type == AgentType.MARKET_MAKER:
            inv_ratio = torch.abs(self.inventories) / max(max_inventory, 1.0)
            # Spread capture: earn half-spread per fill (bid_offset when bid fills,
            # ask_offset when ask fills). With exponential fill decay this peaks at
            # ~2 ticks — PPO learns to quote tight enough to fill regularly.
            spread_income = (
                bid_offset_ticks * filled_bid.float()
                + ask_offset_ticks * filled_ask.float()
            ) * 0.20
            # Linear inventory penalty: gentler than quadratic so it doesn't
            # overwhelm spread_income at moderate inventory levels
            inv_penalty = 0.30 * inv_ratio
            rewards = spread_income - inv_penalty

        elif agent_type == AgentType.MOMENTUM:
            # Trend signal from recent returns
            trend_signal = self.return_history[:, -10:].mean(dim=1) / max(self.vol, 1e-8)
            position_sign = torch.sign(self.inventories)
            alignment = position_sign * trend_signal
            # 2× stronger bonus: fills now align with trend direction (market-order
            # fill model), so the gradient between aligned and mis-aligned positions
            # needs to be large enough to outweigh PnL noise
            trend_bonus = 0.10 * torch.clamp(alignment, min=0.0)
            rewards = pnl + trend_bonus

        elif agent_type == AgentType.MEAN_REVERSION:
            # Per-env hold time: current step - when position opened (0 if flat)
            in_position = self.hold_start_steps >= 0
            per_env_hold = torch.where(
                in_position,
                float(self.step_count) - self.hold_start_steps,
                torch.zeros_like(self.hold_start_steps),
            )
            hold_penalty = 0.001 * torch.clamp(per_env_hold - 20.0, min=0.0)
            rewards = pnl - hold_penalty

        elif agent_type == AgentType.MANIPULATOR:
            # Per-step immediate reward. Cancel-with-spoofs is the primary
            # signal (+0.50). Spoof shaping (+0.05) helps discover the sequence.
            # PnL included for economic grounding.
            # NOTE: Manipulator does not converge to cancel_rate > 0.40 with
            # any tested reward structure. This is a known limitation — PPO
            # struggles with multi-step credit assignment for the SPOOF→CANCEL
            # sequence. The partially-trained policy still provides market
            # disruption in the outer loop.
            cancel_reward = 0.50 * cancel_with_spoofs.float()
            spoof_reward = 0.05 * spoof_mask.float()
            rewards = pnl + cancel_reward + spoof_reward

        else:
            rewards = pnl

        # --- 7. Volume (simulated) ---
        inv_change = filled_buy.float() * 5.0 + filled_sell.float() * 5.0
        volume = inv_change + torch.abs(
            torch.randn(self.batch_size, device=self.device, generator=self._gen)
        ) * math.sqrt(5.0)

        # --- 8. Update histories (vectorized roll) ---
        self.price_history = torch.roll(self.price_history, -1, dims=1)
        self.price_history[:, -1] = self.prices
        self.volume_history = torch.roll(self.volume_history, -1, dims=1)
        self.volume_history[:, -1] = volume
        self.return_history = torch.roll(self.return_history, -1, dims=1)
        self.return_history[:, -1] = price_change / (self.prev_prices + 1e-8)

        # --- 9. Build observations (vectorized) ---
        obs = torch.zeros(
            self.batch_size, ZOO_OBS_DIM, device=self.device, dtype=torch.float32,
        )
        spread = self.tick_size * (
            2.0 + 6.0 * torch.rand(
                self.batch_size, device=self.device, generator=self._gen,
            )
        )
        for i in range(5):
            obs[:, i * 2] = self.prices - spread / 2 - i * self.tick_size
            obs[:, i * 2 + 1] = torch.abs(
                torch.randn(self.batch_size, device=self.device, generator=self._gen)
            ) * 10
            obs[:, 10 + i * 2] = self.prices + spread / 2 + i * self.tick_size
            obs[:, 10 + i * 2 + 1] = torch.abs(
                torch.randn(self.batch_size, device=self.device, generator=self._gen)
            ) * 10
        obs[:, 20:70] = self.price_history
        obs[:, 70:120] = self.volume_history
        obs[:, 120:148] = self.return_history
        obs[:, 148] = 1.0  # BULL regime
        # Inventory feature (normalized to [-1, 1])
        obs[:, 155] = self.inventories / max(max_inventory, 1.0)
        # Spoof count feature (normalized) — manipulator needs this to learn
        # WHEN to cancel (only cancel when spoofs are active). Without it,
        # the agent is blind to its own spoof state and cannot learn the
        # SPOOF→CANCEL sequence.
        obs[:, 156] = self.spoof_counts / 10.0  # normalize by typical max spoofs

        # --- 10. Metrics ---
        # Trade frequency ratio (rolling window)
        baseline_trade_rate = 0.30
        actual_trade_rate = fill_rate  # fill_rate is already fills / valid_steps
        trade_frequency_ratio = actual_trade_rate / baseline_trade_rate

        # Default to inf when no trades have completed yet — prevents MR
        # convergence from trivially passing on a flat agent that never traded.
        hold_time_avg_scalar = (
            float(np.mean(self.completed_hold_times))
            if self.completed_hold_times
            else float("inf")
        )

        metrics = {
            "fill_rate": fill_rate,
            "cancel_rate": cancel_rate,
            "trade_frequency_ratio": trade_frequency_ratio,
            "hold_time_avg": torch.tensor(hold_time_avg_scalar, device=self.device),
            "mean_abs_inventory": torch.abs(self.inventories).mean(),
        }

        return obs, rewards, metrics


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
    # Market maker uses MarketMakerRLNetwork with 4 continuous actions
    # Manipulator gets 6 action types (adds SPOOF_BUY, SPOOF_SELL, CANCEL_ALL)
    if agent_type == AgentType.MARKET_MAKER:
        network: ZooRLNetwork | MarketMakerRLNetwork = MarketMakerRLNetwork(
            obs_dim=ZOO_OBS_DIM, hidden_dim=128,
        ).to(device)
    else:
        action_types = 6 if agent_type == AgentType.MANIPULATOR else 3
        network = ZooRLNetwork(
            obs_dim=ZOO_OBS_DIM, hidden_dim=128, action_types=action_types,
        ).to(device)
    # Manipulator needs higher exploration (entropy_coeff=0.05) to discover
    # the SPOOF→CANCEL sequence across 6 action types. Without this, the
    # policy collapses to BUY/SELL for immediate PnL and never reaches the
    # +0.50 cancel-with-spoofs reward.
    if agent_type == AgentType.MANIPULATOR and ppo_config.entropy_coeff < 0.05:
        from dataclasses import replace
        logger.warning(
            "Overriding entropy_coeff %.4f → 0.05 for manipulator "
            "(6-action space needs higher exploration)",
            ppo_config.entropy_coeff,
        )
        ppo_config = replace(ppo_config, entropy_coeff=0.05)

    ppo_agent = PPOAgent(network, ppo_config, device)

    max_inv = 100.0
    if isinstance(config.params, MarketMakerParams):
        max_inv = float(config.params.max_inventory)

    logger.info(
        "Training zoo agent %s for up to %d steps (target %d) on %s",
        agent_type.value, max_steps, total_steps, device,
    )

    # Select vectorized GPU path or CPU fallback
    if device.type == "cuda":
        return _train_zoo_agent_vectorized(
            agent_type=agent_type,
            config=config,
            network=network,
            ppo_agent=ppo_agent,
            ppo_config=ppo_config,
            max_inv=max_inv,
            total_steps=total_steps,
            max_steps=max_steps,
            eval_interval=eval_interval,
            eval_window=eval_window,
            device=device,
            seed=seed,
        )
    else:
        return _train_zoo_agent_cpu(
            agent_type=agent_type,
            config=config,
            network=network,
            ppo_agent=ppo_agent,
            ppo_config=ppo_config,
            max_inv=max_inv,
            total_steps=total_steps,
            max_steps=max_steps,
            eval_interval=eval_interval,
            eval_window=eval_window,
            device=device,
            seed=seed,
        )


def _train_zoo_agent_vectorized(
    agent_type: AgentType,
    config: AgentConfig,
    network: ZooRLNetwork,
    ppo_agent: PPOAgent,
    ppo_config: PPOConfig,
    max_inv: float,
    total_steps: int,
    max_steps: int,
    eval_interval: int,
    eval_window: int,
    device: torch.device,
    seed: int,
    batch_size: int = 1024,
) -> tuple[ZooRLNetwork, dict[str, list[float]]]:
    """GPU-vectorized training loop for zoo agents.

    Runs batch_size parallel envs on GPU. All simulation and network
    forward passes stay on device — no per-step CPU<->GPU transfers.
    Transitions are accumulated in GPU tensors and bulk-transferred
    to the RolloutBuffer only when the rollout is full.

    Args:
        agent_type: Which agent type to train.
        config: Agent configuration.
        network: ZooRLNetwork (already on device).
        ppo_agent: PPOAgent wrapping the network.
        ppo_config: PPO hyperparameters.
        max_inv: Maximum inventory for reward scaling.
        total_steps: Target training steps.
        max_steps: Maximum steps before stopping.
        eval_interval: Steps between convergence checks.
        eval_window: Unused (metrics come from batch means).
        device: CUDA device.
        seed: Random seed.
        batch_size: Number of parallel environments.

    Returns:
        Tuple of (trained_network, training_history).
    """
    rollout_length = ppo_config.rollout_length

    # MM uses 4 continuous actions, others use 3 (type + 2 continuous)
    action_dim = 4 if agent_type == AgentType.MARKET_MAKER else 3

    # GPU rollout tensors (no numpy buffer — stays on GPU through GAE + PPO)
    gpu_obs = torch.zeros(rollout_length, ZOO_OBS_DIM, device=device)
    gpu_actions = torch.zeros(rollout_length, action_dim, device=device)
    gpu_log_probs = torch.zeros(rollout_length, device=device)
    gpu_rewards = torch.zeros(rollout_length, device=device)
    gpu_values = torch.zeros(rollout_length, device=device)
    gpu_ptr = 0

    # GPU metric ring buffers — avoid per-step .item() CUDA syncs that
    # block the pipeline and cut GPU utilization to ~30-50%.
    _METRIC_RING = 1000
    gpu_ring_rewards = torch.zeros(_METRIC_RING, device=device)
    gpu_ring_inventories = torch.zeros(_METRIC_RING, device=device)
    gpu_ring_fill_rates = torch.zeros(_METRIC_RING, device=device)
    gpu_ring_cancel_rates = torch.zeros(_METRIC_RING, device=device)
    ring_write = 0

    # Create vectorized simulator
    sim = VectorizedZooSimulator(
        batch_size=batch_size,
        initial_price=100.0,
        tick_size=0.01,
        drift=0.0001,
        volatility=0.002,
        device=device,
        seed=seed,
    )

    history: dict[str, list[float]] = {"reward": [], "pnl": []}
    converged = False
    steps_done = 0
    ppo_updates_done = 0
    episode_length = 1000  # reset all envs every 1000 simulator steps
    # Require minimum PPO updates before checking convergence.
    # With batch_size=1024, 500 updates = 512K transitions = meaningful training.
    # Prevents false convergence from batch-mean smoothing.
    min_ppo_updates_before_eval = 500

    # Get initial obs
    sim.reset()
    obs = sim.get_initial_obs()  # (batch_size, ZOO_OBS_DIM)

    while steps_done < max_steps and not converged:
        # Episode reset every episode_length simulator steps
        if sim.step_count >= episode_length:
            sim.reset()
            obs = sim.get_initial_obs()

        # Batched forward pass — all on GPU
        with torch.no_grad():
            actions, log_probs, _, values, _ = network.get_action_and_value(obs)

        # Batched env step — all on GPU
        next_obs, rewards, metrics = sim.step(actions, agent_type, max_inv)

        # Accumulate into GPU rollout tensors
        n_to_add = min(batch_size, rollout_length - gpu_ptr)
        if n_to_add > 0:
            end = gpu_ptr + n_to_add
            gpu_obs[gpu_ptr:end] = obs[:n_to_add]
            gpu_actions[gpu_ptr:end] = actions[:n_to_add]
            gpu_log_probs[gpu_ptr:end] = log_probs[:n_to_add]
            gpu_rewards[gpu_ptr:end] = rewards[:n_to_add]
            gpu_values[gpu_ptr:end] = values.squeeze(-1)[:n_to_add] if values.dim() > 1 else values[:n_to_add]
            gpu_ptr += n_to_add

        obs = next_obs
        steps_done += batch_size

        # GPU metric accumulation — NO .item() sync, stays async
        idx = ring_write % _METRIC_RING
        gpu_ring_rewards[idx] = rewards.mean()
        gpu_ring_inventories[idx] = torch.abs(sim.inventories).mean()
        gpu_ring_fill_rates[idx] = metrics["fill_rate"].mean()
        gpu_ring_cancel_rates[idx] = metrics["cancel_rate"].mean()
        ring_write += 1

        # PPO update when GPU rollout buffer is full.
        # GAE computed on GPU; update_from_gpu avoids numpy round-trip.
        if gpu_ptr >= rollout_length:
            with torch.no_grad():
                last_val = network.get_value(obs[:1]).squeeze()
                advantages = torch.zeros(rollout_length, device=device)
                last_gae = torch.tensor(0.0, device=device)
                for t in reversed(range(rollout_length)):
                    next_val = last_val if t == rollout_length - 1 else gpu_values[t + 1]
                    # Zero GAE at episode boundaries — step t is the last
                    # step of an episode if (t+1) is a multiple of episode_length.
                    # Without this, ~2.3% of gradients are corrupted by stale
                    # bootstrap values from the previous episode.
                    if (t + 1) % episode_length == 0 and t < rollout_length - 1:
                        last_gae = torch.tensor(0.0, device=device)
                        next_val = network.get_value(gpu_obs[t + 1:t + 2]).squeeze()
                    delta = gpu_rewards[t] + ppo_config.gamma * next_val - gpu_values[t]
                    last_gae = delta + ppo_config.gamma * ppo_config.gae_lambda * last_gae
                    advantages[t] = last_gae
                returns = advantages + gpu_values[:rollout_length]

            ppo_agent.update_from_gpu(
                gpu_obs[:rollout_length],
                gpu_actions[:rollout_length],
                gpu_log_probs[:rollout_length],
                advantages,
                returns,
            )
            gpu_ptr = 0
            ppo_updates_done += 1

        # Convergence check — single bulk GPU→CPU sync here only.
        # Gated by minimum PPO updates to prevent false convergence.
        if (steps_done % eval_interval < batch_size
                and steps_done > batch_size
                and ppo_updates_done >= min_ppo_updates_before_eval):
            # Bulk sync: 4 GPU→CPU transfers (instead of 5 per step).
            # Roll the ring so the most-recent entry is last — mean is
            # order-invariant but history/log reads expect recency order.
            ptr = ring_write % _METRIC_RING
            if ring_write <= _METRIC_RING:
                rewards_cpu = gpu_ring_rewards[:ring_write].cpu().numpy()
                inv_cpu = gpu_ring_inventories[:ring_write].cpu().numpy()
                fill_cpu = gpu_ring_fill_rates[:ring_write].cpu().numpy()
                cancel_cpu = gpu_ring_cancel_rates[:ring_write].cpu().numpy()
            else:
                rewards_cpu = torch.roll(gpu_ring_rewards, -ptr).cpu().numpy()
                inv_cpu = torch.roll(gpu_ring_inventories, -ptr).cpu().numpy()
                fill_cpu = torch.roll(gpu_ring_fill_rates, -ptr).cpu().numpy()
                cancel_cpu = torch.roll(gpu_ring_cancel_rates, -ptr).cpu().numpy()

            # Populate history from GPU metrics (bulk, not per-step)
            history["reward"].extend(rewards_cpu[-50:].tolist())
            history["pnl"].extend(rewards_cpu[-50:].tolist())  # proxy

            hold_time_avg = metrics["hold_time_avg"].item()
            trade_freq_ratio = metrics["trade_frequency_ratio"].mean().item()
            eval_metrics = {
                "mean_abs_inventory": float(inv_cpu[-50:].mean()),
                "max_inventory": max_inv,
                "fill_rate": float(fill_cpu[-50:].mean()),
                "trade_frequency_ratio": trade_freq_ratio,
                "avg_hold_time": hold_time_avg,
                "cancel_rate": float(cancel_cpu[-50:].mean()),
            }
            converged, reason = check_convergence(agent_type, eval_metrics)
            logger.info(
                "Zoo %s at %d/%d steps, %d PPO updates (GPU-vec): %s | mean_reward=%.4f",
                agent_type.value, steps_done, max_steps, ppo_updates_done, reason,
                float(rewards_cpu[-50:].mean()),
            )

    if not converged:
        logger.warning(
            "Zoo agent %s did not converge after %d steps — "
            "using RL policy as-is",
            agent_type.value, steps_done,
        )

    # Final bulk sync: ensure history is populated even for short runs
    # that never hit an eval interval.
    if ring_write > 0 and not history["reward"]:
        n = min(ring_write, _METRIC_RING)
        final_rewards = gpu_ring_rewards[:n].cpu().numpy()
        history["reward"].extend(final_rewards.tolist())
        history["pnl"].extend(final_rewards.tolist())

    logger.info("Zoo %s training complete: %d steps, converged=%s (GPU-vec)",
                agent_type.value, steps_done, converged)

    return network, history


def _train_zoo_agent_cpu(
    agent_type: AgentType,
    config: AgentConfig,
    network: ZooRLNetwork,
    ppo_agent: PPOAgent,
    ppo_config: PPOConfig,
    max_inv: float,
    total_steps: int,
    max_steps: int,
    eval_interval: int,
    eval_window: int,
    device: torch.device,
    seed: int,
) -> tuple[ZooRLNetwork, dict[str, list[float]]]:
    """CPU training loop for zoo agents (original numpy simulator).

    Kept as fallback for CPU-only machines and testing.

    Args:
        agent_type: Which agent type to train.
        config: Agent configuration.
        network: ZooRLNetwork (already on device).
        ppo_agent: PPOAgent wrapping the network.
        ppo_config: PPO hyperparameters.
        max_inv: Maximum inventory for reward scaling.
        total_steps: Target training steps.
        max_steps: Maximum steps before stopping.
        eval_interval: Steps between convergence checks.
        eval_window: Number of episodes for rolling evaluation.
        device: CPU device.
        seed: Random seed.

    Returns:
        Tuple of (trained_network, training_history).
    """
    # Create the RL zoo agent wrapper for interaction
    agent = RLZooAgent(
        agent_id=0,
        agent_type=agent_type,
        config=config,
        seed=seed,
        network=network,
        device=device,
    )

    # MM uses 4 continuous actions, others use 3 (type + 2 continuous)
    action_dim = 4 if agent_type == AgentType.MARKET_MAKER else 3

    # Rollout buffer
    buffer = RolloutBuffer(
        buffer_size=ppo_config.rollout_length,
        obs_dim=ZOO_OBS_DIM,
        action_dim=action_dim,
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

    history: dict[str, list[float]] = {"reward": [], "pnl": []}
    converged = False
    steps_done = 0

    # Rolling metrics for convergence
    recent_rewards: list[float] = []
    recent_inventories: list[float] = []
    recent_fill_rates: list[float] = []
    recent_cancel_rates: list[float] = []

    agent.reset()
    sim.reset()

    episode_length = 1000

    while steps_done < max_steps and not converged:
        if steps_done > 0 and steps_done % episode_length == 0:
            agent.reset()
            sim.reset()

        (
            obs, pnl_delta, inventory, fill_rate, cancel_rate,
            current_hold_time, trend_signal, trade_frequency_ratio,
        ) = sim.step(agent)

        # Capture the action that DROVE this step's fills BEFORE agent.act()
        # overwrites _last_action. sim.step() used this action internally;
        # the reward must match the same action for correct credit assignment.
        _prev_action = agent._last_action

        agent.observe(obs)
        agent.act()

        # Extract per-type reward features from the action that drove this step
        _price_offset = 0.0
        _did_spoof = False
        _did_cancel_ws = False
        if _prev_action is not None:
            a = _prev_action.cpu().numpy().squeeze(0)
            act_type = int(a[0])
            if agent_type == AgentType.MARKET_MAKER:
                _price_offset = (abs(float(a[0])) + abs(float(a[1]))) / 2.0 * 5.0
            elif agent_type == AgentType.MANIPULATOR:
                _did_spoof = act_type in (3, 4)
                _did_cancel_ws = (
                    act_type == 5
                    and len(sim._recent_cancels) > 0
                    and sim._recent_cancels[-1]
                )

        reward = compute_zoo_reward(
            agent_type=agent_type,
            pnl_delta=pnl_delta,
            inventory=inventory,
            max_inventory=max_inv,
            fill_rate=fill_rate,
            cancel_rate=cancel_rate,
            hold_time=current_hold_time,
            trend_signal=trend_signal,
            position_sign=float(np.sign(inventory)),
            price_offset=_price_offset,
            did_cancel_with_spoofs=_did_cancel_ws,
            did_spoof=_did_spoof,
        )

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

        if len(recent_rewards) > eval_window * 10:
            recent_rewards = recent_rewards[-eval_window * 10:]
            recent_inventories = recent_inventories[-eval_window * 10:]
            recent_fill_rates = recent_fill_rates[-eval_window * 10:]
            recent_cancel_rates = recent_cancel_rates[-eval_window * 10:]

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

        if steps_done % eval_interval == 0 and steps_done > 0:
            # Convergence metric: average of completed trade hold times
            # (inf if no positions have been closed yet — prevents trivial pass).
            avg_completed_hold = (
                float(np.mean(sim._completed_hold_times))
                if sim._completed_hold_times
                else float("inf")
            )
            eval_metrics = {
                "mean_abs_inventory": float(np.mean(recent_inventories[-eval_window:])),
                "max_inventory": max_inv,
                "fill_rate": float(np.mean(recent_fill_rates[-eval_window:])),
                "trade_frequency_ratio": trade_frequency_ratio,
                "avg_hold_time": avg_completed_hold,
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
    networks: dict[AgentType, ZooRLNetwork | MarketMakerRLNetwork],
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
) -> dict[AgentType, ZooRLNetwork | MarketMakerRLNetwork]:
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

    networks: dict[AgentType, ZooRLNetwork | MarketMakerRLNetwork] = {}
    for agent_type in AgentType:
        ckpt_file = path / f"{agent_type.value}.pt"
        if ckpt_file.exists():
            if agent_type == AgentType.MARKET_MAKER:
                net: ZooRLNetwork | MarketMakerRLNetwork = MarketMakerRLNetwork(
                    obs_dim=ZOO_OBS_DIM, hidden_dim=128,
                )
            else:
                action_types = 6 if agent_type == AgentType.MANIPULATOR else 3
                net = ZooRLNetwork(
                    obs_dim=ZOO_OBS_DIM, hidden_dim=128, action_types=action_types,
                )
            net.load_state_dict(
                torch.load(ckpt_file, map_location=device, weights_only=True)
            )
            net.to(device)
            networks[agent_type] = net
            logger.debug("Loaded zoo checkpoint for %s", agent_type.value)

    logger.info("Loaded %d zoo checkpoints from %s", len(networks), path)
    return networks
