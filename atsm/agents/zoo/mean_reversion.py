"""Mean reversion trader agent using Z-score strategy.

Strategy per PLAN Part 4, lines 281-289:
    Rolling 50-step mean and std of mid-prices
    Z-score = (current_price - rolling_mean) / rolling_std
    Buy if z < -1.5, sell if z > 1.5
    Size proportional to |z - threshold|

Aggressiveness: z_threshold = base_z * (1 - 0.3 * aggressiveness)
    Higher aggressiveness = lower threshold = trades on smaller deviations.
"""

from __future__ import annotations

import numpy as np

from atsm.agents.base import BaseZooAgent
from atsm.core.registry import register_agent
from atsm.core.types import (
    AgentConfig,
    AgentID,
    AgentType,
    AssetID,
    MeanReversionParams,
    Order,
    OrderSide,
)

_BASE_ORDER_SIZE: float = 10.0


@register_agent("mean_reversion")
class MeanReversionTrader(BaseZooAgent):
    """Z-score mean reversion trader.

    Computes a rolling Z-score of mid-prices. When the price deviates
    significantly from the rolling mean (|Z| > threshold), trades to
    profit from the expected reversion to the mean.

    Attributes:
        params: MeanReversionParams (rolling window, z threshold).
        z_threshold: Effective Z-score threshold (scaled by aggressiveness).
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
        """Initialize the mean reversion trader.

        Args:
            agent_id: Unique identifier.
            agent_type: Should be AgentType.MEAN_REVERSION.
            config: Agent configuration with MeanReversionParams.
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

        if isinstance(config.params, MeanReversionParams):
            self.params = config.params
        else:
            self.params = MeanReversionParams()

        # Effective threshold: lower with higher aggressiveness
        # Source: PLAN Part 4, line 287
        self.z_threshold = self.params.base_z_threshold * (
            1.0 - 0.3 * self.aggressiveness
        )
        self.z_threshold = max(self.z_threshold, 0.1)

    def _compute_orders(self) -> list[Order]:
        """Compute Z-score and generate mean reversion orders.

        Returns:
            List with 0 or 1 orders based on Z-score signal.

        Source: PLAN Part 4, lines 283-286
        """
        prices = self._get_price_history(length=self.params.rolling_window)

        if len(prices) < self.params.rolling_window:
            return []

        rolling_mean = self._compute_rolling_mean(
            prices, window=self.params.rolling_window
        )
        rolling_std = self._compute_rolling_std(
            prices, window=self.params.rolling_window
        )

        if rolling_std < 1e-10:
            return []

        current_price = self._get_mid()
        z_score = (current_price - rolling_mean) / rolling_std
        mid = current_price

        max_position = self.params.max_position

        # Buy if z < -threshold (price below mean, expect reversion up)
        if z_score < -self.z_threshold:
            if self.inventory >= max_position:
                return []
            excess = abs(z_score) - self.z_threshold
            size = min(
                _BASE_ORDER_SIZE * (1.0 + excess),
                float(max_position - self.inventory),
            )
            size = max(size, 1.0)
            return [
                self._make_limit_order(
                    side=OrderSide.BUY,
                    price=mid + self.tick_size,
                    quantity=size,
                )
            ]

        # Sell if z > threshold (price above mean, expect reversion down)
        if z_score > self.z_threshold:
            if self.inventory <= -max_position:
                return []
            excess = abs(z_score) - self.z_threshold
            size = min(
                _BASE_ORDER_SIZE * (1.0 + excess),
                float(max_position + self.inventory),
            )
            size = max(size, 1.0)
            return [
                self._make_limit_order(
                    side=OrderSide.SELL,
                    price=mid - self.tick_size,
                    quantity=size,
                )
            ]

        return []
