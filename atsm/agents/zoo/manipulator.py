"""Manipulator agent using spoof-and-trade strategy.

Strategy per PLAN Part 4, lines 291-302 (3-phase cycle):
    1. SPOOF (3-5 steps): Place large fake LIMIT orders (10x normal size),
       3-5 ticks from best quote. Creates illusion of demand/supply.
       The orders are renewed at every step around the current price, so that
       they stay close to the market without being filled.
    2. WAIT (2-5 steps): Other agents react, pushing price. The fake orders
       stay in the book.
    3. TRADE (1 step): Cancel all spoofs via cancel_orders(). Place real
       MARKET order on opposite side to profit from price movement.
    4. Repeat in opposite direction.

Aggressiveness: spoof_size_multiplier = base * (1 + aggressiveness)
"""

from __future__ import annotations

import enum

from atsm.agents.base import BaseZooAgent
from atsm.core.registry import register_agent
from atsm.core.types import (
    AgentConfig,
    AgentID,
    AgentType,
    AssetID,
    ManipulatorParams,
    Order,
    OrderID,
    OrderSide,
    OrderType,
)


class _Phase(enum.Enum):
    """Internal state machine for the manipulator's 3-phase cycle."""

    SPOOF = "SPOOF"
    WAIT = "WAIT"
    TRADE = "TRADE"


# Base order size for the real trade
_REAL_TRADE_SIZE: float = 20.0


@register_agent("manipulator")
class ManipulatorAgent(BaseZooAgent):
    """Spoof-and-trade manipulator.

    Runs a 3-phase cycle: place large fake orders to move the price,
    wait for other agents to react, then cancel the fakes and trade
    on the opposite side to profit from the induced price movement.

    This agent overrides cancel_orders() to track its fake orders separately
    from its real ones.

    Attributes:
        params: ManipulatorParams (phase durations, spoof multiplier).
        spoof_multiplier: Effective spoof size = base * (1 + aggressiveness).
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
        """Initialize the manipulator.

        Args:
            agent_id: Unique identifier.
            agent_type: Should be AgentType.MANIPULATOR.
            config: Agent configuration with ManipulatorParams.
            seed: Random seed for per-agent RNG.
            asset_id: Which asset to trade.
            tick_size: Minimum price increment.
            episode_length: Total steps per episode.
        """
        super().__init__(
            agent_id=agent_id,
            agent_type=agent_type,
            config=config,
            seed=seed,
            asset_id=asset_id,
            tick_size=tick_size,
            episode_length=episode_length,
        )

        if isinstance(config.params, ManipulatorParams):
            self.params = config.params
        else:
            self.params = ManipulatorParams()

        # Effective spoof size multiplier
        # Source: PLAN Part 4, line 299
        self.spoof_multiplier = self.params.base_spoof_multiplier * (
            1.0 + self.aggressiveness
        )

        # Phase state machine
        self._phase: _Phase = _Phase.SPOOF
        self._phase_steps_remaining: int = 0
        self._spoof_direction: OrderSide = OrderSide.BUY
        self._spoof_order_ids: list[OrderID] = []
        self._num_spoofs: int = 0
        self._reference_price: float | None = None

        # Initialize first cycle
        self._start_new_cycle()

    def set_reference_price(self, price: float) -> None:
        """Set the price that the fake orders are placed around.

        Prices move by much more than the distance of the fake orders within a
        step. Orders that stay at an old price would be a gift to every strategy
        that trades often.

        Args:
            price: Current fundamental price of the traded asset.
        """
        self._reference_price = price

    def cancel_orders(self) -> list[OrderID]:
        """Cancel all fake orders of the previous step.

        In the SPOOF and WAIT phases they are placed again at the current price.
        In the TRADE phase they are gone before the real order is placed.

        Returns:
            List of order IDs to cancel.
        """
        ids = list(self._spoof_order_ids)
        self._spoof_order_ids.clear()
        return ids

    def _compute_orders(self) -> list[Order]:
        """Execute the current phase of the spoof-and-trade cycle.

        Returns:
            List of orders for this step.

        Source: PLAN Part 4, lines 292-298
        """
        self._phase_steps_remaining -= 1

        if self._phase == _Phase.SPOOF:
            orders = self._execute_spoof_phase()
            if self._phase_steps_remaining <= 0:
                self._transition_to(_Phase.WAIT)
            return orders

        elif self._phase == _Phase.WAIT:
            orders = self._place_spoofs()
            if self._phase_steps_remaining <= 0:
                self._transition_to(_Phase.TRADE)
            return orders

        elif self._phase == _Phase.TRADE:
            orders = self._execute_trade_phase()
            # Start new cycle in opposite direction
            self._spoof_direction = (
                OrderSide.SELL
                if self._spoof_direction == OrderSide.BUY
                else OrderSide.BUY
            )
            self._start_new_cycle()
            return orders

        return []

    def _execute_spoof_phase(self) -> list[Order]:
        """Add one fake order and renew the existing ones.

        Returns:
            One order per step spent in the SPOOF phase.
        """
        self._num_spoofs += 1
        return self._place_spoofs()

    def _place_spoofs(self) -> list[Order]:
        """Place the fake orders 3-5 ticks from the current price.

        Returns:
            List of limit orders on the side of the spoof.
        """
        price = self._reference_price
        if price is None:
            price = self._get_mid()
        sign = -1.0 if self._spoof_direction == OrderSide.BUY else 1.0

        orders = []
        for _ in range(self._num_spoofs):
            # The ID only goes into _spoof_order_ids, not _outstanding_orders.
            order_id = self._next_order_id
            self._next_order_id += 1
            self._spoof_order_ids.append(order_id)
            tick_offset = float(self.rng.integers(3, 6))
            orders.append(
                Order(
                    order_id=order_id,
                    agent_id=self.agent_id,
                    asset_id=self.asset_id,
                    order_type=OrderType.LIMIT,
                    side=self._spoof_direction,
                    price=price + sign * tick_offset * self.tick_size,
                    quantity=_REAL_TRADE_SIZE * self.spoof_multiplier,
                    timestamp=self._step,
                )
            )
        return orders

    def _execute_trade_phase(self) -> list[Order]:
        """Cancel spoofs and place real MARKET order on opposite side.

        The cancellation happens in cancel_orders() which is called
        before act() each step. Here we place the real trade.

        Returns:
            List with 1 market order on the opposite side of the spoof.

        Source: PLAN Part 4, lines 296-297
        """
        # Trade on the OPPOSITE side of the spoof
        if self._spoof_direction == OrderSide.BUY:
            # Spoofed buying pressure -> price pushed up -> sell to profit
            trade_side = OrderSide.SELL
        else:
            # Spoofed selling pressure -> price pushed down -> buy to profit
            trade_side = OrderSide.BUY

        return [self._make_market_order(side=trade_side, quantity=_REAL_TRADE_SIZE)]

    def _transition_to(self, phase: _Phase) -> None:
        """Transition to a new phase with appropriate duration.

        Args:
            phase: The phase to transition to.
        """
        self._phase = phase
        if phase == _Phase.SPOOF:
            self._num_spoofs = 0
            self._phase_steps_remaining = int(
                self.rng.integers(
                    self.params.spoof_phase_min, self.params.spoof_phase_max + 1
                )
            )
        elif phase == _Phase.WAIT:
            self._phase_steps_remaining = int(
                self.rng.integers(
                    self.params.wait_phase_min, self.params.wait_phase_max + 1
                )
            )
        elif phase == _Phase.TRADE:
            self._phase_steps_remaining = 1

    def _start_new_cycle(self) -> None:
        """Start a new spoof-and-trade cycle."""
        self._transition_to(_Phase.SPOOF)

    def _on_reset(self) -> None:
        """Reset manipulator cycle state."""
        self._phase = _Phase.SPOOF
        self._phase_steps_remaining = 0
        self._spoof_order_ids.clear()
        self._reference_price = None
        # Randomly choose initial spoof direction
        self._spoof_direction = (
            OrderSide.BUY if self.rng.random() < 0.5 else OrderSide.SELL
        )
        self._start_new_cycle()
