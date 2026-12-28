"""Market maker agent using the Avellaneda-Stoikov (2008) model.

Strategy per PLAN Part 4, lines 254-268:
    Reservation price: r = mid - q * gamma * sigma^2 * (T - t)
    Optimal spread: delta = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/kappa)
    Posts bid at r - delta/2, ask at r + delta/2
    Cancels and replaces all outstanding orders each step
    Position limits: |inventory| < max_inventory (default 100 shares)

    q = current inventory
    gamma = risk aversion = base_gamma * (1 + aggressiveness)
    sigma = rolling 20-step realized volatility
    kappa = estimated order arrival intensity
    T = episode_length, t = current step

Aggressiveness: higher gamma -> wider spreads -> fewer fills but less inventory risk.

Reference: Avellaneda, M. & Stoikov, S. (2008). "High-frequency trading in a
    limit order book." Quantitative Finance, 8(3), 217-224.
"""

from __future__ import annotations

import math

from atsm.agents.base import BaseZooAgent
from atsm.core.registry import register_agent
from atsm.core.types import (
    AgentConfig,
    AgentID,
    AgentType,
    AssetID,
    MarketMakerParams,
    Order,
    OrderSide,
)

# Default order size for market maker quotes
_DEFAULT_QUOTE_SIZE: float = 100.0


@register_agent("market_maker")
class MarketMakerAgent(BaseZooAgent):
    """Avellaneda-Stoikov market maker.

    Continuously quotes two-sided markets (bid and ask) using the A-S
    optimal market-making framework. Cancels and replaces all outstanding
    orders every step to track the reservation price.

    Attributes:
        params: MarketMakerParams (base_gamma, max_inventory, kappa).
        gamma: Effective risk aversion (base_gamma scaled by aggressiveness).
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
        """Initialize the market maker.

        Args:
            agent_id: Unique identifier.
            agent_type: Should be AgentType.MARKET_MAKER.
            config: Agent configuration with MarketMakerParams.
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

        # Extract market-maker-specific params
        if isinstance(config.params, MarketMakerParams):
            self.params = config.params
        else:
            self.params = MarketMakerParams()

        # Effective risk aversion: gamma = base_gamma * (1 + aggressiveness)
        # Source: PLAN Part 4, line 265
        self.gamma = self.params.base_gamma * (1.0 + self.aggressiveness)

        # Fundamental price to quote around, set by the environment each step
        self._reference_price: float | None = None

    def set_reference_price(self, price: float) -> None:
        """Set the fundamental price that quotes are centred on.

        Quoting around the book's own mid-price would leave the traded price
        without any link to the fundamental price.

        Args:
            price: Current fundamental price of the traded asset.
        """
        self._reference_price = price

    def _on_reset(self) -> None:
        """Forget the reference price of the previous episode."""
        self._reference_price = None

    def _compute_orders(self) -> list[Order]:
        """Compute bid and ask quotes using Avellaneda-Stoikov model.

        Cancels all outstanding orders first (handled by base class
        cancel_orders()), then places new bid and ask.

        Returns:
            List of 0, 1, or 2 orders (bid and/or ask).

        Source: PLAN Part 4, lines 257-264
        """
        mid = (
            self._reference_price
            if self._reference_price is not None
            else self._get_mid()
        )
        prices = self._get_price_history(length=50)
        sigma = self._compute_rolling_volatility(prices, window=20)

        # Avoid division by zero or degenerate cases
        if sigma < 1e-10:
            sigma = 1e-10

        # Compute reservation price and optimal spread.
        # Normalize time to [0, 1]: A-S formula requires a fraction, not raw steps.
        r, delta = self.compute_reservation_and_spread(
            mid_price=mid,
            inventory=self.inventory,
            sigma=sigma,
            time_remaining=self._remaining_steps() / self._episode_length,
        )

        bid_price = r - delta / 2.0
        ask_price = r + delta / 2.0

        # Ensure positive prices
        bid_price = max(bid_price, self.tick_size)
        ask_price = max(ask_price, bid_price + self.tick_size)

        orders: list[Order] = []

        # Post bid if not at max long inventory
        if self.inventory < self.params.max_inventory:
            orders.append(
                self._make_limit_order(
                    side=OrderSide.BUY,
                    price=bid_price,
                    quantity=_DEFAULT_QUOTE_SIZE,
                )
            )

        # Post ask if not at max short inventory
        if self.inventory > -self.params.max_inventory:
            orders.append(
                self._make_limit_order(
                    side=OrderSide.SELL,
                    price=ask_price,
                    quantity=_DEFAULT_QUOTE_SIZE,
                )
            )

        return orders

    def compute_reservation_and_spread(
        self,
        mid_price: float,
        inventory: float,
        sigma: float,
        time_remaining: float,
    ) -> tuple[float, float]:
        """Compute A-S reservation price and optimal spread.

        Formulas:
            r = mid - q * gamma * sigma^2 * (T - t)
            delta = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/kappa)

        Args:
            mid_price: Current mid-price.
            inventory: Current position (q). Positive = long.
            sigma: Rolling realized volatility.
            time_remaining: Normalized time fraction [0, 1] remaining in episode.

        Returns:
            Tuple of (reservation_price, optimal_spread).

        Source: PLAN Part 4, lines 257-261;
            Avellaneda & Stoikov (2008), Equations 10-11
        """
        gamma = self.gamma
        kappa = self.params.kappa

        # Reservation price
        reservation = mid_price - inventory * gamma * sigma**2 * time_remaining

        # Optimal spread
        spread = gamma * sigma**2 * time_remaining + (2.0 / gamma) * math.log(
            1.0 + gamma / kappa
        )

        return reservation, spread

    def _on_reset(self) -> None:
        """No additional reset needed for market maker."""
