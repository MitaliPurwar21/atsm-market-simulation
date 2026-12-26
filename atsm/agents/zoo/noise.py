"""Noise trader agent — always rule-based, never upgraded to RL.

Strategy per PLAN Part 4, lines 304-310:
    Each step: 40% do nothing, 25% buy LIMIT, 25% sell LIMIT, 10% cancel oldest
    Order size: LogNormal(mu=2.0, sigma=1.0), capped at 50
    Order price: mid_price + Uniform(-5, +5) * tick_size
    No position limits

Aggressiveness scales activity probability and price offset range.
Uses per-agent RNG (self.rng) — never global np.random.
"""

from __future__ import annotations

from atsm.agents.base import BaseZooAgent
from atsm.core.registry import register_agent
from atsm.core.types import (
    AgentConfig,
    AgentID,
    AgentType,
    AssetID,
    NoiseParams,
    Order,
    OrderSide,
)


# Oldest orders are withdrawn beyond this number. Without a limit, stale orders
# pile up and pin the price when the fundamental price moves away.
_MAX_RESTING_ORDERS: int = 5


@register_agent("noise")
class NoiseTrader(BaseZooAgent):
    """Random noise trader providing background liquidity.

    Always rule-based — never upgraded to RL. Provides random order flow
    that creates realistic market microstructure noise. The noise trader
    has no position limits and no strategic intent.

    Aggressiveness effect:
        Higher aggressiveness increases activity probability and widens
        the price offset range, making the trader more aggressive in
        both frequency and pricing.

    Attributes:
        params: NoiseParams with probabilities and size distribution.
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
        """Initialize the noise trader.

        Args:
            agent_id: Unique identifier.
            agent_type: Should be AgentType.NOISE.
            config: Agent configuration with NoiseParams.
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

        # Extract noise-specific params
        if isinstance(config.params, NoiseParams):
            self.params = config.params
        else:
            self.params = NoiseParams()

        # Scale probabilities by aggressiveness
        # Higher aggressiveness = more activity (less do-nothing)
        agg = self.aggressiveness
        raw_nothing = self.params.do_nothing_prob / agg
        raw_buy = self.params.buy_prob * agg
        raw_sell = self.params.sell_prob * agg
        raw_cancel = self.params.cancel_prob * agg

        # Re-normalize to sum to 1.0
        total = raw_nothing + raw_buy + raw_sell + raw_cancel
        self._prob_nothing = raw_nothing / total
        self._prob_buy = raw_buy / total
        self._prob_sell = raw_sell / total
        self._prob_cancel = raw_cancel / total

        # Price deviation scaled by aggressiveness
        self._price_dev_ticks = int(self.params.price_deviation_ticks * agg)

        # Flag set by _compute_orders when the cancel action is drawn.
        # Consumed (and reset) by cancel_orders() the same step.
        self._cancel_this_step: bool = False

    def _compute_orders(self) -> list[Order]:
        """Generate a random action: do nothing, buy, sell, or cancel oldest.

        Returns:
            List with 0 or 1 orders.

        Source: PLAN Part 4, lines 305-309
        """
        # Sample action from categorical distribution
        roll = self.rng.random()

        if roll < self._prob_nothing:
            # Do nothing
            return []

        elif roll < self._prob_nothing + self._prob_buy:
            # Place a BUY LIMIT order
            return [self._make_random_limit(OrderSide.BUY)]

        elif roll < self._prob_nothing + self._prob_buy + self._prob_sell:
            # Place a SELL LIMIT order
            return [self._make_random_limit(OrderSide.SELL)]

        else:
            # Cancel action: set flag for cancel_orders() to consume this step.
            # Cancellation is handled via cancel_orders(); no new order emitted.
            self._cancel_this_step = True
            return []

    def cancel_orders(self) -> list[int]:
        """Cancel the oldest outstanding order when the cancel action was drawn.

        Uses the flag set by _compute_orders() so the cancel decision is made
        in one place — the categorical roll. This prevents independent
        double-sampling that would corrupt the intended 10/25/25/40% distribution.

        Returns:
            List with 0 or 1 order IDs to cancel.

        Source: PLAN Part 4, line 306
        """
        keep = _MAX_RESTING_ORDERS
        if self._cancel_this_step:
            keep = min(keep, len(self._outstanding_orders) - 1)
        self._cancel_this_step = False
        expired: list[int] = []
        while self._outstanding_orders and len(self._outstanding_orders) > keep:
            expired.append(self._outstanding_orders.popleft())
        return expired

    def _make_random_limit(self, side: OrderSide) -> Order:
        """Create a random LIMIT order.

        Size: LogNormal(mu, sigma), capped at max_order_size
        Price: mid_price + Uniform(-dev, +dev) * tick_size

        Args:
            side: BUY or SELL.

        Returns:
            A new LIMIT order.

        Source: PLAN Part 4, lines 307-308
        """
        mid = self._get_mid()

        # Random order size: LogNormal distribution, capped
        raw_size = self.rng.lognormal(
            mean=self.params.order_size_mu,
            sigma=self.params.order_size_sigma,
        )
        quantity = min(raw_size, float(self.params.max_order_size))
        quantity = max(quantity, 1.0)  # at least 1 share

        # Random price offset: Uniform(-dev, +dev) ticks from mid
        tick_offset = self.rng.integers(
            -self._price_dev_ticks, self._price_dev_ticks + 1
        )
        raw_price = mid + float(tick_offset) * self.tick_size

        # Ensure price is positive
        price = max(raw_price, self.tick_size)

        return self._make_limit_order(side=side, price=price, quantity=quantity)

    def _on_reset(self) -> None:
        """Reset cancel flag."""
        self._cancel_this_step = False
