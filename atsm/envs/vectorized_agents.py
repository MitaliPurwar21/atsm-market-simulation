"""Batched agent action computation for GPU market simulation.

Replicates the EXACT logic from each agent's _compute_orders() and
rl_wrapper.py as tensor operations. Both RL and rule-based paths.
All formulas, edge cases, and thresholds match the CPU code precisely.

Reference files:
    - atsm/agents/zoo/rl_wrapper.py (RL action decode)
    - atsm/agents/zoo/market_maker.py (Avellaneda-Stoikov)
    - atsm/agents/zoo/momentum.py (EMA crossover)
    - atsm/agents/zoo/mean_reversion.py (Z-score)
    - atsm/agents/zoo/manipulator.py (3-phase state machine)
    - atsm/agents/zoo/noise.py (categorical + lognormal)
    - atsm/agents/zoo/institutional.py (TWAP + vol-adaptive)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from atsm.envs.vectorized_orderbook import BID, ASK


# =====================================================================
# RL action decode (replicates rl_wrapper.py exactly)
# =====================================================================


def decode_mm_rl_actions(
    raw: torch.Tensor,
    mid: torch.Tensor,
    tick_size: float,
    base_order_size: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode MarketMakerRLNetwork outputs to bid/ask price+size.

    Replicates rl_wrapper.py lines 530-547 exactly.
    Always emits 2 LIMIT orders (no inventory gating in RL path).

    Args:
        raw: (N, 4) network outputs [bid_off, ask_off, bid_sz, ask_sz].
        mid: (N,) mid prices.
        tick_size: Minimum price increment.
        base_order_size: Base order size (default 10.0).

    Returns:
        bid_price, ask_price, bid_size, ask_size — each (N,).
    """
    bid_ticks = torch.abs(raw[:, 0]) * 5.0  # raw is already tanh'd by network
    ask_ticks = torch.abs(raw[:, 1]) * 5.0
    bid_price = torch.clamp(mid - bid_ticks * tick_size, min=tick_size)
    ask_price = torch.clamp(mid + ask_ticks * tick_size, min=tick_size)
    bid_size = base_order_size * torch.clamp(raw[:, 2], min=0.1, max=1.0)
    ask_size = base_order_size * torch.clamp(raw[:, 3], min=0.1, max=1.0)
    return bid_price, ask_price, bid_size, ask_size


def decode_zoo_rl_actions(
    action_type: torch.Tensor,
    raw_continuous: torch.Tensor,
    mid: torch.Tensor,
    tick_size: float,
    base_order_size: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode ZooRLNetwork outputs to side, price, size, and has_order mask.

    Replicates rl_wrapper.py lines 549-577 exactly.
    BOTH BUY and SELL use mid + |offset| * tick (matches code, not docstring).
    Action types 3-5 (manipulator SPOOF/CANCEL): NO orders emitted.

    Args:
        action_type: (N,) int — 0=nothing, 1=buy, 2=sell, [3-5 manip].
        raw_continuous: (N, 2) — [tanh_price, sigmoid_size].
        mid: (N,) mid prices.
        tick_size: Minimum price increment.
        base_order_size: Base order size.

    Returns:
        side: (N,) int — BID=0 or ASK=1.
        price: (N,) order price.
        size: (N,) order size.
        has_order: (N,) bool — whether this agent emits an order.
    """
    price_ticks = torch.abs(raw_continuous[:, 0]) * 5.0
    price = torch.clamp(mid + price_ticks * tick_size, min=tick_size)
    size = base_order_size * torch.clamp(raw_continuous[:, 1], min=0.1, max=1.0)

    side = torch.where(action_type == 1, BID, ASK)  # BUY=BID, SELL=ASK
    has_order = (action_type == 1) | (action_type == 2)

    return side, price, size, has_order


# =====================================================================
# Rule-based: Market Maker (Avellaneda-Stoikov 2008)
# Replicates market_maker.py _compute_orders() exactly.
# =====================================================================


def compute_mm_rule_based(
    mid: torch.Tensor,
    price_history: torch.Tensor,
    inventory: torch.Tensor,
    step: int,
    episode_length: int,
    base_gamma: float,
    aggressiveness: float,
    kappa: float,
    max_inventory: float,
    tick_size: float,
    quote_size: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """Compute A-S bid/ask quotes.

    Args:
        mid: (N,) mid prices.
        price_history: (N, 50) last 50 prices per agent.
        inventory: (N,) current inventory.
        step: Current episode step.
        episode_length: Total steps per episode.
        base_gamma: Risk aversion parameter.
        aggressiveness: Agent aggressiveness.
        kappa: Order arrival intensity.
        max_inventory: Position limit.
        tick_size: Minimum price increment.
        quote_size: Fixed order size.

    Returns:
        bid_price, ask_price, bid_qty, ask_qty, bid_mask, ask_mask.
    """
    # Volatility from 20 log-returns (needs 21 prices: prices[-(window+1):])
    # Matches base.py _compute_rolling_volatility(prices, window=20)
    recent = price_history[:, -21:]  # (N, 21)
    safe = torch.clamp(recent, min=1.0)
    log_returns = torch.diff(torch.log(safe), dim=-1)  # (N, 20)
    sigma = torch.std(log_returns, dim=-1, correction=1)  # ddof=1
    sigma = torch.clamp(sigma, min=1e-10)

    # Time fraction with floor: max(1, T-t) / T, never 0
    # Matches base.py _remaining_steps()
    time_frac = max(1, episode_length - step) / episode_length

    gamma = base_gamma * (1.0 + aggressiveness)

    # Reservation price and optimal spread (A-S Equations 10-11)
    reservation = mid - inventory * gamma * sigma ** 2 * time_frac
    spread = gamma * sigma ** 2 * time_frac + (2.0 / gamma) * math.log(
        1.0 + gamma / kappa
    )

    bid = reservation - spread / 2
    ask = reservation + spread / 2

    # Price clamps (matches market_maker.py lines 129-131)
    bid = torch.clamp(bid, min=tick_size)
    ask = torch.clamp(ask, min=bid + tick_size)

    # Conditional quoting based on inventory limits
    # (matches market_maker.py lines 136-154)
    bid_mask = inventory < max_inventory
    ask_mask = inventory > -max_inventory
    bid_qty = torch.where(bid_mask, torch.tensor(quote_size), torch.tensor(0.0))
    ask_qty = torch.where(ask_mask, torch.tensor(quote_size), torch.tensor(0.0))

    return bid, ask, bid_qty, ask_qty, bid_mask, ask_mask


# =====================================================================
# Rule-based: Momentum (EMA crossover)
# Replicates momentum.py _compute_orders() exactly.
# =====================================================================


def compute_momentum_rule_based(
    mid: torch.Tensor,
    price_history: torch.Tensor,
    inventory: torch.Tensor,
    fast_weights: torch.Tensor,
    slow_weights: torch.Tensor,
    base_threshold: float,
    aggressiveness: float,
    max_position: float,
    tick_size: float,
    base_size: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute EMA crossover signal and generate orders.

    Uses closed-form EMA via weighted dot product (verified < 1e-14 error
    vs sequential recurrence).

    Args:
        mid: (N,) mid prices.
        price_history: (N, 50) last 50 prices.
        inventory: (N,) current inventory.
        fast_weights: (50,) precomputed fast EMA weights.
        slow_weights: (50,) precomputed slow EMA weights.
        base_threshold: Signal threshold before aggressiveness scaling.
        aggressiveness: Agent aggressiveness.
        max_position: Absolute position limit.
        tick_size: Minimum price increment.
        base_size: Base order size.

    Returns:
        side: (N,) int — BID or ASK.
        price: (N,) order price.
        size: (N,) order size.
        has_order: (N,) bool — whether to emit an order.
    """
    # Closed-form EMA final values
    fast_val = (price_history * fast_weights.unsqueeze(0)).sum(dim=-1)  # (N,)
    slow_val = (price_history * slow_weights.unsqueeze(0)).sum(dim=-1)

    # Signal = (fast - slow) / slow
    signal = (fast_val - slow_val) / slow_val.clamp(min=1e-10)
    threshold = base_threshold / (1.0 + aggressiveness)

    # Buy/sell masks with asymmetric inventory capacity
    buy_signal = signal > threshold
    sell_signal = signal < -threshold
    buy_mask = buy_signal & (inventory < max_position)
    sell_mask = sell_signal & (inventory > -max_position)

    # Size scales with signal strength, floored at 1.0
    excess = torch.abs(signal) / threshold
    buy_size = torch.clamp(
        torch.min(base_size * excess, max_position - inventory), min=1.0,
    )
    sell_size = torch.clamp(
        torch.min(base_size * excess, max_position + inventory), min=1.0,
    )

    # Degenerate series check: all prices identical → no order
    all_same = (price_history.max(dim=-1).values - price_history.min(dim=-1).values) < 1e-10
    buy_mask = buy_mask & ~all_same
    sell_mask = sell_mask & ~all_same

    # Combine
    has_order = buy_mask | sell_mask
    side = torch.where(buy_mask, BID, ASK)
    price = torch.where(buy_mask, mid + tick_size, mid - tick_size)
    size = torch.where(buy_mask, buy_size, sell_size)

    return side, price, size, has_order


# =====================================================================
# Rule-based: Mean Reversion (Z-score)
# Replicates mean_reversion.py _compute_orders() exactly.
# =====================================================================


def compute_mr_rule_based(
    mid: torch.Tensor,
    price_history: torch.Tensor,
    inventory: torch.Tensor,
    base_z_threshold: float,
    aggressiveness: float,
    max_position: float,
    tick_size: float,
    base_size: float = 10.0,
    rolling_window: int = 50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Z-score and generate mean reversion orders.

    Args:
        mid: (N,) mid prices.
        price_history: (N, >=50) price history.
        inventory: (N,) current inventory.
        base_z_threshold: Base Z-score threshold.
        aggressiveness: Agent aggressiveness.
        max_position: Absolute position limit.
        tick_size: Minimum price increment.
        base_size: Base order size.
        rolling_window: Window for mean/std computation.

    Returns:
        side, price, size, has_order.
    """
    recent = price_history[:, -rolling_window:]  # (N, 50)
    rolling_mean = recent.mean(dim=-1)
    raw_std = recent.std(dim=-1, correction=1)  # ddof=1

    # Guard: degenerate series (all prices identical) → no order.
    # Matches mean_reversion.py line 108: `if rolling_std < 1e-10: return []`
    degenerate = raw_std < 1e-10
    rolling_std = raw_std.clamp(min=1e-10)

    z_score = (mid - rolling_mean) / rolling_std

    # Threshold with aggressiveness scaling and floor at 0.1
    z_thresh = max(base_z_threshold * (1.0 - 0.3 * aggressiveness), 0.1)

    buy_signal = z_score < -z_thresh
    sell_signal = z_score > z_thresh
    buy_mask = buy_signal & (inventory < max_position) & ~degenerate
    sell_mask = sell_signal & (inventory > -max_position) & ~degenerate

    # Size = BASE * (1 + |z| - threshold), asymmetric capacity, floor at 1.0
    excess = torch.abs(z_score) - z_thresh
    buy_size = torch.clamp(
        torch.min(base_size * (1.0 + excess), max_position - inventory), min=1.0,
    )
    sell_size = torch.clamp(
        torch.min(base_size * (1.0 + excess), max_position + inventory), min=1.0,
    )

    has_order = buy_mask | sell_mask
    side = torch.where(buy_mask, BID, ASK)
    price = torch.where(buy_mask, mid + tick_size, mid - tick_size)
    size = torch.where(buy_mask, buy_size, sell_size)

    return side, price, size, has_order


# =====================================================================
# Rule-based: Noise (categorical + lognormal)
# Replicates noise.py exactly.
# =====================================================================


def compute_noise_actions(
    mid: torch.Tensor,
    aggressiveness: float,
    tick_size: float,
    gen: torch.Generator,
    device: torch.device,
    do_nothing_prob: float = 0.40,
    buy_prob: float = 0.25,
    sell_prob: float = 0.25,
    cancel_prob: float = 0.10,
    price_dev_ticks: int = 5,
    order_size_mu: float = 2.0,
    order_size_sigma: float = 1.0,
    max_order_size: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute noise trader actions.

    4-way categorical: nothing/buy/sell/cancel. Probabilities scaled by
    aggressiveness and re-normalized. Cancel sets a flag (resolved in
    cancel pass). Matches noise.py exactly.

    Args:
        mid: (N,) mid prices.
        aggressiveness: Agent aggressiveness.
        tick_size: Minimum price increment.
        gen: Torch random generator.
        device: Torch device.
        do_nothing_prob-cancel_prob: Base action probabilities.
        price_dev_ticks: Base price deviation in ticks.
        order_size_mu/sigma: LogNormal size parameters.
        max_order_size: Maximum order size.

    Returns:
        side: (N,) BID or ASK.
        price: (N,) order price.
        size: (N,) order size.
        has_order: (N,) bool — emit a BUY or SELL order.
        cancel_flag: (N,) bool — cancel oldest outstanding order.
    """
    N = mid.shape[0]
    agg = aggressiveness

    # Scale probabilities by aggressiveness, re-normalize
    raw_nothing = do_nothing_prob / agg
    raw_buy = buy_prob * agg
    raw_sell = sell_prob * agg
    raw_cancel = cancel_prob * agg
    total = raw_nothing + raw_buy + raw_sell + raw_cancel
    p_nothing = raw_nothing / total
    p_buy = raw_buy / total
    p_sell = raw_sell / total
    # p_cancel = raw_cancel / total  # implicit

    # Single roll per agent (matches noise.py _compute_orders)
    roll = torch.rand(N, device=device, generator=gen)
    action_nothing = roll < p_nothing
    action_buy = (roll >= p_nothing) & (roll < p_nothing + p_buy)
    action_sell = (roll >= p_nothing + p_buy) & (roll < p_nothing + p_buy + p_sell)
    action_cancel = roll >= (p_nothing + p_buy + p_sell)

    # Price: mid + randint(-dev, dev+1) * tick
    dev = int(price_dev_ticks * agg)
    tick_offset = torch.randint(
        -dev, dev + 1, (N,), device=device, generator=gen,
    ).float()
    price = torch.clamp(mid + tick_offset * tick_size, min=tick_size)

    # Size: LogNormal(mu, sigma), clamped [1, max_order_size]
    # torch.randn * sigma + mu gives normal, then exp for lognormal
    normal_sample = torch.randn(N, device=device, generator=gen) * order_size_sigma + order_size_mu
    size = torch.clamp(torch.exp(normal_sample), min=1.0, max=max_order_size)

    side = torch.where(action_buy, BID, ASK)
    has_order = action_buy | action_sell
    cancel_flag = action_cancel

    return side, price, size, has_order, cancel_flag


# =====================================================================
# Rule-based: Institutional (TWAP + vol-adaptive)
# Replicates institutional.py exactly.
# =====================================================================


def compute_institutional_actions(
    mid: torch.Tensor,
    remaining_target: torch.Tensor,
    step: int,
    episode_length: int,
    vol_history: torch.Tensor,
    volatility_adaptive: bool,
    volatility_threshold: float,
    tick_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute TWAP slice with vol-adaptive pacing.

    Args:
        mid: (N,) mid prices.
        remaining_target: (N,) shares remaining to acquire.
        step: Current episode step.
        episode_length: Total steps per episode.
        vol_history: (N, 20) rolling volatility buffer.
        volatility_adaptive: Whether to use vol-adaptive pacing.
        volatility_threshold: Vol multiplier threshold for pacing.
        tick_size: Minimum price increment.

    Returns:
        side, price, size, has_order.
    """
    # TWAP slice: remaining / remaining_steps
    # Matches base.py _remaining_steps(): max(1, T - t)
    steps_left = max(1, episode_length - step)
    per_step = remaining_target / steps_left

    # Vol-adaptive pacing (only after warmup: step > 5)
    # Matches institutional.py lines 107-112
    if volatility_adaptive and step > 5:
        current_vol = vol_history[:, -1]
        avg_vol = vol_history.mean(dim=-1)
        vol_high = (avg_vol > 0) & (current_vol > volatility_threshold * avg_vol)
        per_step = torch.where(vol_high, per_step * 0.5, per_step)

    # Order generation: emit order as long as remaining_target >= 1.0.
    # The CPU code has NO gate on per_step magnitude — it always emits,
    # with size floored at 1.0. The only gate is on remaining_target.
    # (matches institutional.py line 98: `if abs(remaining_target) < 1.0: return []`)
    has_order = torch.abs(remaining_target) >= 1.0

    buy_mask = has_order & (per_step > 0)
    side = torch.where(buy_mask, BID, ASK)
    price = torch.where(buy_mask, mid + tick_size, mid - tick_size)
    size = torch.clamp(torch.abs(per_step), min=1.0)

    return side, price, size, has_order


# =====================================================================
# Manipulator state machine (3-phase cycle)
# Replicates manipulator.py exactly.
# =====================================================================

# Phase constants
PHASE_SPOOF: int = 0
PHASE_WAIT: int = 1
PHASE_TRADE: int = 2


class ManipulatorState:
    """Batched manipulator state machine for GPU simulation.

    Each of N manipulator instances has independent phase, countdown,
    and spoof direction. Replicates the 3-phase cycle from manipulator.py:
        SPOOF (3-5 steps) → WAIT (2-5 steps) → TRADE (1 step) → flip → repeat

    Args:
        N: Number of manipulator instances (batch_size * num_manipulators).
        device: Torch device.
        gen: Torch random generator.
    """

    def __init__(
        self,
        N: int,
        device: torch.device,
        gen: torch.Generator,
        base_spoof_multiplier: float = 10.0,
        aggressiveness: float = 1.0,
        spoof_phase_min: int = 3,
        spoof_phase_max: int = 5,
        wait_phase_min: int = 2,
        wait_phase_max: int = 5,
    ) -> None:
        self.N = N
        self.device = device
        self.gen = gen
        self.spoof_multiplier = base_spoof_multiplier * (1.0 + aggressiveness)
        self.spoof_phase_min = spoof_phase_min
        self.spoof_phase_max = spoof_phase_max
        self.wait_phase_min = wait_phase_min
        self.wait_phase_max = wait_phase_max
        self.real_trade_size = 20.0

        # State tensors
        self.phase = torch.zeros(N, device=device, dtype=torch.long)
        self.steps_remaining = torch.zeros(N, device=device, dtype=torch.long)
        self.direction = torch.zeros(N, device=device, dtype=torch.long)  # 0=BUY, 1=SELL

    def reset(self) -> None:
        """Reset all manipulators for a new episode."""
        self.phase.fill_(PHASE_SPOOF)
        # Random initial direction
        self.direction = (
            torch.rand(self.N, device=self.device, generator=self.gen) > 0.5
        ).long()
        # Random initial spoof duration
        self.steps_remaining = torch.randint(
            self.spoof_phase_min, self.spoof_phase_max + 1,
            (self.N,), device=self.device, generator=self.gen,
        )

    def step(
        self, mid: torch.Tensor, tick_size: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor]:
        """Advance state machine and compute orders.

        Returns:
            side: (N,) order side.
            price: (N,) order price.
            size: (N,) order size.
            has_order: (N,) bool — emit an order this step.
            cancel_spoofs: (N,) bool — cancel all spoofs this step (TRADE phase).
            is_market_order: (N,) bool — whether order is MARKET (TRADE) vs LIMIT (SPOOF).
        """
        self.steps_remaining -= 1

        in_spoof = self.phase == PHASE_SPOOF
        in_wait = self.phase == PHASE_WAIT
        in_trade = self.phase == PHASE_TRADE

        # --- SPOOF phase: LIMIT order on spoof side ---
        # BUY spoof placed BELOW mid, SELL spoof placed ABOVE mid
        # (matches manipulator.py lines 184-189)
        spoof_offset = torch.randint(
            3, 6, (self.N,), device=self.device, generator=self.gen,
        ).float()
        spoof_price_buy = mid - spoof_offset * tick_size
        spoof_price_sell = mid + spoof_offset * tick_size
        spoof_price = torch.where(
            self.direction == 0, spoof_price_buy, spoof_price_sell,
        )
        spoof_side = self.direction  # 0=BUY, 1=SELL (same as direction)
        spoof_size = torch.full(
            (self.N,), self.real_trade_size * self.spoof_multiplier,
            device=self.device,
        )

        # --- TRADE phase: MARKET order on OPPOSITE side ---
        trade_side = 1 - self.direction  # opposite
        trade_price = mid  # market order, price is mid (will cross)
        trade_size = torch.full((self.N,), self.real_trade_size, device=self.device)

        # Combine based on phase
        side = torch.where(in_spoof, spoof_side, trade_side)
        price = torch.where(in_spoof, spoof_price, trade_price)
        size = torch.where(in_spoof, spoof_size, trade_size)
        has_order = in_spoof | in_trade  # WAIT emits nothing
        cancel_spoofs = in_trade  # cancel all spoofs in TRADE phase
        is_market_order = in_trade  # TRADE uses MARKET, SPOOF uses LIMIT

        # --- Phase transitions ---
        spoof_expired = in_spoof & (self.steps_remaining <= 0)
        wait_expired = in_wait & (self.steps_remaining <= 0)
        # TRADE is always 1 step

        # SPOOF → WAIT
        new_wait_dur = torch.randint(
            self.wait_phase_min, self.wait_phase_max + 1,
            (self.N,), device=self.device, generator=self.gen,
        )
        self.phase = torch.where(spoof_expired, PHASE_WAIT, self.phase)
        self.steps_remaining = torch.where(spoof_expired, new_wait_dur, self.steps_remaining)

        # WAIT → TRADE
        self.phase = torch.where(wait_expired, PHASE_TRADE, self.phase)
        self.steps_remaining = torch.where(wait_expired, torch.ones_like(self.steps_remaining), self.steps_remaining)

        # TRADE → SPOOF (new cycle, flip direction)
        new_spoof_dur = torch.randint(
            self.spoof_phase_min, self.spoof_phase_max + 1,
            (self.N,), device=self.device, generator=self.gen,
        )
        self.phase = torch.where(in_trade, PHASE_SPOOF, self.phase)
        self.steps_remaining = torch.where(in_trade, new_spoof_dur, self.steps_remaining)
        self.direction = torch.where(in_trade, 1 - self.direction, self.direction)

        return side, price, size, has_order, cancel_spoofs, is_market_order


# =====================================================================
# EMA weight precomputation
# =====================================================================


def precompute_ema_weights(
    length: int, span: int, device: torch.device,
) -> torch.Tensor:
    """Precompute closed-form EMA weights for dot-product EMA.

    Matches base.py _compute_ema_final() exactly:
        weights[0] = (1-alpha)^(T-1)  (initialization term)
        weights[i] = alpha * (1-alpha)^(T-1-i) for i >= 1

    Args:
        length: Number of price observations (T).
        span: EMA span (alpha = 2 / (span + 1)).
        device: Torch device.

    Returns:
        (length,) weight tensor. Dot product with prices gives EMA final value.
    """
    alpha = 2.0 / (span + 1)
    decay = 1.0 - alpha
    exponents = torch.arange(length - 1, -1, -1, device=device, dtype=torch.float32)
    weights = alpha * decay ** exponents
    weights[0] = decay ** (length - 1)
    return weights
