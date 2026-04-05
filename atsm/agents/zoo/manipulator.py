"""Manipulator agent using spoof-and-trade strategy.

Strategy per PLAN Part 4, lines 291-302 (3-phase cycle):
    1. SPOOF (3-5 steps): Place large fake LIMIT orders (10x normal size),
       3-5 ticks from best quote. Creates illusion of demand/supply.
    2. WAIT (2-5 steps): Other agents react, pushing price.
    3. TRADE (1 step): Cancel all spoofs via cancel_orders(). Place real
       MARKET order on opposite side to profit from price movement.
    4. Repeat in opposite direction.

Aggressiveness: spoof_size_multiplier = base * (1 + aggressiveness)
"""

from __future__ import annotations

import enum

import numpy as np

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

    This agent overrides cancel_orders() to selectively cancel only
    during the TRADE phase (cancelling all spoofs at once).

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
        self._entry_price: float = 0.0

        # Initialize first cycle
        self._start_new_cycle()

    def cancel_orders(self) -> list[OrderID]:
        """Cancel orders selectively based on current phase.

        During TRADE phase: cancel all spoof orders (the key manipulation step).
        During SPOOF/WAIT phases: cancel nothing (spoofs must stay visible).

        Returns:
            List of order IDs to cancel.

        Source: PLAN Part 4, line 297
        """
        if self._phase == _Phase.TRADE:
            ids = list(self._spoof_order_ids)
            self._spoof_order_ids.clear()
            return ids
        return []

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
            if self._phase_steps_remaining <= 0:
                self._transition_to(_Phase.TRADE)
            return []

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
        """Place large fake LIMIT orders to create illusion of demand/supply.

        Spoofs are placed 3-5 ticks from the best quote on the spoof side,
        with size = normal_size * spoof_multiplier.

        Returns:
            List with 1 spoof order.

        Source: PLAN Part 4, lines 293-294
        """
        mid = self._get_mid()
        self._entry_price = mid

        # Spoof distance: 3-5 ticks from best quote
        tick_offset = self.rng.integers(3, 6)
        spoof_size = _REAL_TRADE_SIZE * self.spoof_multiplier

        if self._spoof_direction == OrderSide.BUY:
            price = mid - float(tick_offset) * self.tick_size
            side = OrderSide.BUY
        else:
            price = mid + float(tick_offset) * self.tick_size
            side = OrderSide.SELL

        # Create spoof order directly — bypass _make_limit_order so the ID
        # only goes into _spoof_order_ids, not _outstanding_orders.
        order_id = self._next_order_id
        self._next_order_id += 1
        order = Order(
            order_id=order_id,
            agent_id=self.agent_id,
            asset_id=self.asset_id,
            order_type=OrderType.LIMIT,
            side=side,
            price=price,
            quantity=spoof_size,
            timestamp=self._step,
        )
        self._spoof_order_ids.append(order_id)
        return [order]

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
            self._spoof_order_ids.clear()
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
        self._entry_price = 0.0
        # Randomly choose initial spoof direction
        self._spoof_direction = (
            OrderSide.BUY if self.rng.random() < 0.5 else OrderSide.SELL
        )
        self._start_new_cycle()
