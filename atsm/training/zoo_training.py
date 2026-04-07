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
        """Reset all batch_size environments."""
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
        return obs

    def step(
        self,
        actions: torch.Tensor,
        agent_type: AgentType,
        max_inventory: float = 100.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step all environments in parallel using tensor operations.

        Args:
            actions: (batch_size, 3) tensor with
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

        # --- 1. GBM price update (vectorized) ---
        z = torch.randn(
            self.batch_size, device=self.device, generator=self._gen,
        )
        self.prev_prices = self.prices.clone()
        self.prices = self.prices * torch.exp(
            (self.drift - 0.5 * self.vol ** 2) + self.vol * z
        )
        price_change = self.prices - self.prev_prices

        # --- 2. Decode actions ---
        action_types = actions[:, 0].long()

        # Track previous inventory for hold time
        prev_inv = self.inventories.clone()

        # --- 3. Fill simulation (vectorized) ---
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

        # BUY fill: base 0.15 (not 0.30) + price move bonus, scaled by offset
        buy_fill_prob = (0.15 + 0.35 * torch.clamp(
            -price_change / (self.prices * 0.001 + 1e-8), min=0.0,
        )) * offset_penalty
        buy_fill_prob = torch.clamp(buy_fill_prob, min=0.01, max=0.7)
        buy_rand = torch.rand(
            self.batch_size, device=self.device, generator=self._gen,
        )
        filled_buy = (buy_rand < buy_fill_prob) & buy_mask

        # SELL fill: same logic, price rose = better for seller
        sell_fill_prob = (0.15 + 0.35 * torch.clamp(
            price_change / (self.prices * 0.001 + 1e-8), min=0.0,
        )) * offset_penalty
        sell_fill_prob = torch.clamp(sell_fill_prob, min=0.01, max=0.7)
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

        # For non-manipulator: DO_NOTHING counts as a cancel
        if agent_type != AgentType.MANIPULATOR:
            self.recent_cancels[:, self.ring_ptr] = nothing_mask.float()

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
            inv_penalty = 0.1 * inv_ratio ** 2
            fill_bonus = 0.01 * fill_rate
            rewards = pnl - inv_penalty + fill_bonus

        elif agent_type == AgentType.MOMENTUM:
            # Trend signal from recent returns
            trend_signal = self.return_history[:, -10:].mean(dim=1) / max(self.vol, 1e-8)
            position_sign = torch.sign(self.inventories)
            alignment = position_sign * trend_signal
            trend_bonus = 0.05 * torch.clamp(alignment, min=0.0)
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
            cancel_bonus = 0.02 * cancel_rate
            rewards = pnl + cancel_bonus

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

        # --- 10. Metrics ---
        # Trade frequency ratio (rolling window)
        baseline_trade_rate = 0.30
        actual_trade_rate = fill_rate  # fill_rate is already fills / valid_steps
        trade_frequency_ratio = actual_trade_rate / baseline_trade_rate

        hold_time_avg_scalar = (
            float(np.mean(self.completed_hold_times))
            if self.completed_hold_times
            else 0.0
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
    # Manipulator gets 6 action types (adds SPOOF_BUY, SPOOF_SELL, CANCEL_ALL)
    action_types = 6 if agent_type == AgentType.MANIPULATOR else 3
    network = ZooRLNetwork(
        obs_dim=ZOO_OBS_DIM, hidden_dim=128, action_types=action_types,
    ).to(device)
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

    # Rollout buffer (numpy-backed, filled in bulk)
    buffer = RolloutBuffer(
        buffer_size=rollout_length,
        obs_dim=ZOO_OBS_DIM,
        action_dim=3,
    )

    # GPU accumulation tensors
    gpu_obs = torch.zeros(rollout_length, ZOO_OBS_DIM, device=device)
    gpu_actions = torch.zeros(rollout_length, 3, device=device)
    gpu_log_probs = torch.zeros(rollout_length, device=device)
    gpu_rewards = torch.zeros(rollout_length, device=device)
    gpu_values = torch.zeros(rollout_length, device=device)
    gpu_ptr = 0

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

    # Rolling metrics for convergence (scalar, updated per batch)
    recent_rewards: list[float] = []
    recent_inventories: list[float] = []
    recent_fill_rates: list[float] = []
    recent_cancel_rates: list[float] = []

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

        # Track scalar metrics (batch means, cheap)
        mean_reward = rewards.mean().item()
        mean_pnl = (sim.inventories * (sim.prices - sim.prev_prices) * 0.01).mean().item()
        history["reward"].append(mean_reward)
        history["pnl"].append(mean_pnl)
        recent_rewards.append(mean_reward)
        recent_inventories.append(torch.abs(sim.inventories).mean().item())
        recent_fill_rates.append(metrics["fill_rate"].mean().item())
        recent_cancel_rates.append(metrics["cancel_rate"].mean().item())

        # Bound rolling windows
        if len(recent_rewards) > 500:
            recent_rewards = recent_rewards[-500:]
            recent_inventories = recent_inventories[-500:]
            recent_fill_rates = recent_fill_rates[-500:]
            recent_cancel_rates = recent_cancel_rates[-500:]

        # PPO update when GPU accumulation buffer is full
        if gpu_ptr >= rollout_length:
            # Bulk transfer GPU -> CPU numpy
            buffer.obs[:rollout_length] = gpu_obs.cpu().numpy()
            buffer.actions[:rollout_length] = gpu_actions.cpu().numpy()
            buffer.log_probs[:rollout_length] = gpu_log_probs.cpu().numpy()
            buffer.rewards[:rollout_length] = gpu_rewards.cpu().numpy()
            buffer.values[:rollout_length] = gpu_values.cpu().numpy()
            buffer.terminateds[:rollout_length] = 0.0
            buffer.ptr = rollout_length

            # Bootstrap value for GAE
            with torch.no_grad():
                # Use first env's obs as representative
                last_value = network.get_value(obs[:1]).item()

            buffer.compute_gae(
                last_value=last_value,
                last_terminated=False,
                gamma=ppo_config.gamma,
                gae_lambda=ppo_config.gae_lambda,
            )
            ppo_agent.update(buffer)
            buffer.reset()
            gpu_ptr = 0
            ppo_updates_done += 1

        # Convergence check — gated by minimum PPO updates to prevent
        # false convergence from batch-mean smoothing over 1024 envs
        if (steps_done % eval_interval < batch_size
                and steps_done > batch_size
                and ppo_updates_done >= min_ppo_updates_before_eval):
            hold_time_avg = metrics["hold_time_avg"].item()
            trade_freq_ratio = metrics["trade_frequency_ratio"].mean().item()
            eval_metrics = {
                "mean_abs_inventory": float(np.mean(recent_inventories[-50:])),
                "max_inventory": max_inv,
                "fill_rate": float(np.mean(recent_fill_rates[-50:])),
                "trade_frequency_ratio": trade_freq_ratio,
                "avg_hold_time": hold_time_avg,
                "cancel_rate": float(np.mean(recent_cancel_rates[-50:])),
            }
            converged, reason = check_convergence(agent_type, eval_metrics)
            logger.info(
                "Zoo %s at %d/%d steps, %d PPO updates (GPU-vec): %s | mean_reward=%.4f",
                agent_type.value, steps_done, max_steps, ppo_updates_done, reason,
                float(np.mean(recent_rewards[-50:])),
            )

    if not converged:
        logger.warning(
            "Zoo agent %s did not converge after %d steps — "
            "using RL policy as-is",
            agent_type.value, steps_done,
        )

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

    # Rollout buffer
    buffer = RolloutBuffer(
        buffer_size=ppo_config.rollout_length,
        obs_dim=ZOO_OBS_DIM,
        action_dim=3,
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
            hold_time_avg, trend_signal, trade_frequency_ratio,
        ) = sim.step(agent)

        agent.observe(obs)
        agent.act()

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
