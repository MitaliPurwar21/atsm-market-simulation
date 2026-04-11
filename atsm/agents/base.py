"""Concrete base class for all zoo agents.

Extends the BaseAgent ABC with shared functionality that all zoo agents need:
- Inventory and position tracking
- Outstanding order management with cancel_orders()
- Observation parsing helpers for the 156-dim zoo layout
- Order ID generation
- Common technical indicators (EMA, rolling volatility)

Zoo observation layout (156 floats):
    Per-asset features (148):
        L2 orderbook: 20 (5 bid price+qty interleaved + 5 ask price+qty interleaved)
        Price history: 50 (last 50 mid-prices)
        Volume history: 50 (last 50 step-volumes)
        Recent log-returns: 28 (last 28 log-returns)
    Regime one-hot: 3 (BULL, BEAR, CRISIS)
    Opponent features: 4 (order flow imbalance, cancel rate, volume concentration, spread trend)
    Inventory: 1 (normalized inventory / max_inventory, in [-1, 1])

Source: PLAN Part 4, lines 238-248
"""

from __future__ import annotations

import logging
from collections import deque

import numpy as np
from numpy.typing import NDArray

from atsm.core.interfaces import BaseAgent
from atsm.core.types import (
    AgentConfig,
    AgentID,
    AgentType,
    AssetID,
    Order,
    OrderID,
    OrderSide,
    OrderType,
    Regime,
)

logger = logging.getLogger(__name__)

# Zoo observation layout offsets (single asset, 156-dim)
_L2_OFFSET: int = 0
_L2_SIZE: int = 20
_PRICE_HIST_OFFSET: int = 20
_PRICE_HIST_SIZE: int = 50
_VOLUME_HIST_OFFSET: int = 70
_VOLUME_HIST_SIZE: int = 50
_RETURNS_OFFSET: int = 120
_RETURNS_SIZE: int = 28
_PER_ASSET_SIZE: int = 148
_REGIME_OFFSET: int = 148
_REGIME_SIZE: int = 3
_OPPONENT_OFFSET: int = 151
_OPPONENT_SIZE: int = 4


class BaseZooAgent(BaseAgent):
    """Concrete base class for all zoo agents.

    Provides shared infrastructure that all six zoo agent types use:
    inventory tracking, outstanding order management, observation parsing,
    order generation, and common technical indicators.

    Subclasses must implement:
        _compute_orders() -> list[Order]: the agent's trading strategy
        _on_reset() -> None: agent-specific reset logic

    Attributes:
        asset_id: Which asset this agent trades (zoo agents are single-asset).
        inventory: Current position in shares (positive=long, negative=short).
        tick_size: Minimum price increment for this asset's order book.
        aggressiveness: Scaling parameter from AgentConfig.
    """

    def __init__(
        self,
        agent_id: AgentID,
        agent_type: AgentType,
        config: AgentConfig,
        seed: int = 42,
        asset_id: AssetID = 0,
        tick_size: float = 0.01,
        episode_length: int = 1000,
    ) -> None:
        """Initialize the zoo agent base.

        Args:
            agent_id: Unique identifier for this agent instance.
            agent_type: Which type of agent this is.
            config: Agent-specific configuration.
            seed: Random seed for this agent's RNG.
            asset_id: Which asset this agent trades.
            tick_size: Minimum price increment.
            episode_length: Total steps per episode.
        """
        super().__init__(
            agent_id=agent_id,
            agent_type=agent_type,
            config=config,
            seed=seed,
        )
        self.asset_id = asset_id
        self.tick_size = tick_size
        self.aggressiveness = config.aggressiveness
        self._episode_length = episode_length

        # Position tracking
        self.inventory: float = 0.0
        self._cash: float = 0.0

        # Outstanding order tracking for cancel_orders()
        self._outstanding_orders: deque[OrderID] = deque()

        # Order ID counter — offset well above any order book-generated ID
        # to prevent namespace collision with seed orders (IDs 0–99).
        # Each agent gets a 100K-ID block starting at 10M.
        self._next_order_id: int = 10_000_000 + agent_id * 100_000

        # Step counter
        self._step: int = 0

    # -----------------------------------------------------------------------
    # BaseAgent interface implementation
    # -----------------------------------------------------------------------

    def observe(self, state: NDArray[np.float64]) -> None:
        """Store current market observation.

        Args:
            state: 156-dim zoo observation vector.
        """
        self._state = state
        self._step += 1

    def act(self) -> list[Order]:
        """Produce orders by delegating to _compute_orders().

        Returns:
            List of orders from the agent's strategy.
        """
        if self._state is None:
            return []
        return self._compute_orders()

    def cancel_orders(self) -> list[OrderID]:
        """Return all outstanding order IDs to cancel.

        Default: cancel everything from previous step. Subclasses can
        override for selective cancellation (e.g., manipulator keeps spoofs).

        Returns:
            List of order IDs to cancel.
        """
        ids = list(self._outstanding_orders)
        self._outstanding_orders.clear()
        return ids

    def reset(self) -> None:
        """Reset agent state for a new episode."""
        self._state = None
        self.inventory = 0.0
        self._cash = 0.0
        self._outstanding_orders.clear()
        # Reset order ID counter to block base — order book clears on reset
        # so recycled IDs are safe, and this prevents block exhaustion after
        # ~8 episodes (100K IDs / ~12.5K per episode).
        self._next_order_id = 10_000_000 + self.agent_id * 100_000
        self._step = 0
        self._on_reset()

    # -----------------------------------------------------------------------
    # Methods for subclasses to implement
    # -----------------------------------------------------------------------

    def _compute_orders(self) -> list[Order]:
        """Compute orders for this timestep — subclasses MUST override.

        Returns:
            List of orders from the agent's trading strategy.

        Raises:
            NotImplementedError: Always, unless overridden.
        """
        raise NotImplementedError("Subclasses must implement _compute_orders()")

    def _on_reset(self) -> None:
        """Agent-specific reset logic — subclasses may override.

        Called at the end of reset() after base state is cleared.
        Default is no-op.
        """

    # -----------------------------------------------------------------------
    # Observation parsing helpers (156-dim zoo layout)
    # -----------------------------------------------------------------------

    def _get_mid(self, asset_id: AssetID = 0) -> float:
        """Get mid-price from the L2 book in the observation.

        For zoo agents, asset_id is always 0 (single-asset view).
        L2 layout: [bid_p1, bid_q1, bid_p2, bid_q2, ..., ask_p1, ask_q1, ...]

        Args:
            asset_id: Ignored for zoo agents (always 0).

        Returns:
            Mid-price estimate.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called before _get_mid()")
        best_bid_price = self._state[_L2_OFFSET]  # first bid price
        best_ask_price = self._state[_L2_OFFSET + 10]  # first ask price
        if best_bid_price <= 0 or best_ask_price <= 0:
            # Fallback to first price in history
            return float(self._state[_PRICE_HIST_OFFSET + _PRICE_HIST_SIZE - 1])
        return float((best_bid_price + best_ask_price) / 2.0)

    def _get_best_bid(self) -> float:
        """Get best bid price from the observation.

        Returns:
            Best bid price.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called first")
        return float(self._state[_L2_OFFSET])

    def _get_best_ask(self) -> float:
        """Get best ask price from the observation.

        Returns:
            Best ask price.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called first")
        return float(self._state[_L2_OFFSET + 10])

    def _get_price_history(
        self, asset_id: AssetID = 0, length: int = 50
    ) -> NDArray[np.float64]:
        """Get recent price history from the observation.

        Args:
            asset_id: Ignored for zoo agents (always 0).
            length: Number of prices to return (max 50).

        Returns:
            Array of recent mid-prices, most recent last.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called first")
        length = min(length, _PRICE_HIST_SIZE)
        start = _PRICE_HIST_OFFSET + _PRICE_HIST_SIZE - length
        return self._state[start : start + length].copy()

    def _get_volume_history(self, length: int = 50) -> NDArray[np.float64]:
        """Get recent volume history from the observation.

        Args:
            length: Number of volumes to return (max 50).

        Returns:
            Array of recent step-volumes, most recent last.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called first")
        length = min(length, _VOLUME_HIST_SIZE)
        start = _VOLUME_HIST_OFFSET + _VOLUME_HIST_SIZE - length
        return self._state[start : start + length].copy()

    def _get_recent_returns(self, length: int = 28) -> NDArray[np.float64]:
        """Get recent log-returns from the observation.

        Args:
            length: Number of returns to return (max 28).

        Returns:
            Array of recent log-returns, most recent last.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called first")
        length = min(length, _RETURNS_SIZE)
        start = _RETURNS_OFFSET + _RETURNS_SIZE - length
        return self._state[start : start + length].copy()

    def _get_regime(self) -> Regime:
        """Get current regime from the observation's one-hot encoding.

        Returns:
            Current Regime enum value.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called first")
        regime_vec = self._state[_REGIME_OFFSET : _REGIME_OFFSET + _REGIME_SIZE]
        return Regime(int(np.argmax(regime_vec)))

    def _get_opponent_features(self) -> NDArray[np.float64]:
        """Get the 4 opponent modeling features from the observation.

        Returns:
            Array of 4 floats: order flow imbalance, cancel rate,
            volume concentration, spread trend.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called first")
        return self._state[_OPPONENT_OFFSET : _OPPONENT_OFFSET + _OPPONENT_SIZE].copy()

    # -----------------------------------------------------------------------
    # Technical indicator helpers
    # -----------------------------------------------------------------------

    def _compute_ema(
        self, values: NDArray[np.float64], span: int
    ) -> NDArray[np.float64]:
        """Compute exponential moving average (sequential recurrence).

        Args:
            values: Input time series.
            span: EMA span (decay factor alpha = 2 / (span + 1)).

        Returns:
            EMA array of same length as input.
        """
        alpha = 2.0 / (span + 1)
        ema = np.zeros_like(values)
        ema[0] = values[0]
        for i in range(1, len(values)):
            ema[i] = alpha * values[i] + (1 - alpha) * ema[i - 1]
        return ema

    def _compute_ema_final(
        self, values: NDArray[np.float64], span: int
    ) -> float:
        """Compute final EMA value via closed-form weighted dot product.

        Mathematically identical to _compute_ema(values, span)[-1] but
        avoids the sequential loop. GPU-vectorizable: the weights tensor
        can be precomputed once and reused across 2048+ parallel envs.

        Derivation: EMA recurrence ema[i] = alpha*x[i] + (1-alpha)*ema[i-1]
        with ema[0] = x[0] expands to:
            EMA[T-1] = (1-alpha)^(T-1) * x[0]
                     + sum_{i=1}^{T-1} alpha * (1-alpha)^(T-1-i) * x[i]

        Args:
            values: Input time series (length T).
            span: EMA span (decay factor alpha = 2 / (span + 1)).

        Returns:
            Final EMA value (scalar).
        """
        T = len(values)
        if T == 0:
            return 0.0
        if T == 1:
            return float(values[0])

        alpha = 2.0 / (span + 1)
        decay = 1.0 - alpha

        # weights[i] = alpha * decay^(T-1-i) for i >= 1
        # weights[0] = decay^(T-1) (initialization term, no alpha factor)
        exponents = np.arange(T - 1, -1, -1, dtype=np.float64)
        weights = alpha * decay ** exponents
        weights[0] = decay ** (T - 1)

        return float(weights @ values)

    def _compute_rolling_volatility(
        self, prices: NDArray[np.float64], window: int = 20
    ) -> float:
        """Compute rolling realized volatility from price history.

        Args:
            prices: Recent price history.
            window: Rolling window size.

        Returns:
            Standard deviation of log-returns over the window.
        """
        if len(prices) < 2:
            return 0.0
        recent = prices[-min(window + 1, len(prices)) :]
        safe_prices = np.where(recent > 0, recent, 1.0)
        log_returns = np.diff(np.log(safe_prices))
        if len(log_returns) < 2:
            return 0.0
        return float(np.std(log_returns, ddof=1))

    def _compute_rolling_mean(
        self, values: NDArray[np.float64], window: int = 50
    ) -> float:
        """Compute rolling mean of a series.

        Args:
            values: Input time series.
            window: Rolling window size.

        Returns:
            Mean of the last `window` values.
        """
        recent = values[-min(window, len(values)) :]
        return float(np.mean(recent))

    def _compute_rolling_std(
        self, values: NDArray[np.float64], window: int = 50
    ) -> float:
        """Compute rolling standard deviation of a series.

        Args:
            values: Input time series.
            window: Rolling window size.

        Returns:
            Standard deviation of the last `window` values.
        """
        recent = values[-min(window, len(values)) :]
        if len(recent) < 2:
            return 0.0
        return float(np.std(recent, ddof=1))

    # -----------------------------------------------------------------------
    # Order creation helpers
    # -----------------------------------------------------------------------

    def _make_limit_order(
        self,
        side: OrderSide,
        price: float,
        quantity: float,
    ) -> Order:
        """Create a LIMIT order and track it as outstanding.

        Args:
            side: BUY or SELL.
            price: Limit price (will be rounded to tick_size by order book).
            quantity: Order size in shares.

        Returns:
            A new Order object.
        """
        order_id = self._next_order_id
        self._next_order_id += 1
        order = Order(
            order_id=order_id,
            agent_id=self.agent_id,
            asset_id=self.asset_id,
            order_type=OrderType.LIMIT,
            side=side,
            price=price,
            quantity=quantity,
            timestamp=self._step,
        )
        self._outstanding_orders.append(order_id)
        return order

    def _make_market_order(
        self,
        side: OrderSide,
        quantity: float,
    ) -> Order:
        """Create a MARKET order.

        Args:
            side: BUY or SELL.
            quantity: Order size in shares.

        Returns:
            A new Order object.
        """
        order_id = self._next_order_id
        self._next_order_id += 1
        return Order(
            order_id=order_id,
            agent_id=self.agent_id,
            asset_id=self.asset_id,
            order_type=OrderType.MARKET,
            side=side,
            price=0.0,
            quantity=quantity,
            timestamp=self._step,
        )

    def _remaining_steps(self) -> int:
        """Return number of steps remaining in the episode.

        Returns:
            Steps remaining (at least 1 to avoid division by zero).
        """
        return max(1, self._episode_length - self._step)
