"""Momentum trader agent using EMA crossover strategy.

Strategy per PLAN Part 4, lines 270-279:
    Fast EMA (span=10), slow EMA (span=50) of mid-prices
    Signal = (fast_ema - slow_ema) / slow_ema
    Buy if signal > threshold, sell if signal < -threshold
    Size proportional to |signal|, limit orders at mid +/- 1 tick
    Maximum position: 200 shares

Aggressiveness: threshold = base_threshold / (1 + aggressiveness)
    Higher aggressiveness = lower trigger = more frequent trading.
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
    MomentumParams,
    Order,
    OrderSide,
)

# Base order size for momentum trades (scaled by signal strength)
_BASE_ORDER_SIZE: float = 10.0


@register_agent("momentum")
class MomentumTrader(BaseZooAgent):
    """EMA crossover momentum trader.

    Computes fast and slow EMAs of mid-prices. When the fast EMA crosses
    above the slow EMA by more than a threshold, buys. When it crosses
    below, sells. Trade size is proportional to signal strength.

    Attributes:
        params: MomentumParams (EMA spans, threshold, max position).
        threshold: Effective signal threshold (scaled by aggressiveness).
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
        """Initialize the momentum trader.

        Args:
            agent_id: Unique identifier.
            agent_type: Should be AgentType.MOMENTUM.
            config: Agent configuration with MomentumParams.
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

        if isinstance(config.params, MomentumParams):
            self.params = config.params
        else:
            self.params = MomentumParams()

        # Effective threshold: lower with higher aggressiveness
        # Source: PLAN Part 4, line 277
        self.threshold = self.params.base_threshold / (1.0 + self.aggressiveness)

    def _compute_orders(self) -> list[Order]:
        """Compute momentum signal and generate orders.

        Returns:
            List with 0 or 1 orders based on EMA crossover signal.

        Source: PLAN Part 4, lines 272-276
        """
        prices = self._get_price_history(length=self.params.slow_ema_span)

        # Need enough data for slow EMA
        if len(prices) < self.params.slow_ema_span:
            return []

        # Avoid degenerate price series
        if np.all(prices == prices[0]):
            return []

        # Final EMA values via closed-form dot product (no sequential loop).
        # GPU-vectorizable: weights precomputed, one matmul across all envs.
        fast_val = self._compute_ema_final(prices, span=self.params.fast_ema_span)
        slow_val = self._compute_ema_final(prices, span=self.params.slow_ema_span)

        # Signal = (fast - slow) / slow
        if abs(slow_val) < 1e-10:
            return []
        signal = (fast_val - slow_val) / slow_val

        mid = self._get_mid()

        # Buy if signal > threshold
        if signal > self.threshold:
            if self.inventory >= self.params.max_position:
                return []
            size = min(
                _BASE_ORDER_SIZE * abs(signal) / self.threshold,
                float(self.params.max_position - self.inventory),
            )
            size = max(size, 1.0)
            return [
                self._make_limit_order(
                    side=OrderSide.BUY,
                    price=mid + self.tick_size,
                    quantity=size,
                )
            ]

        # Sell if signal < -threshold
        if signal < -self.threshold:
            if self.inventory <= -self.params.max_position:
                return []
            size = min(
                _BASE_ORDER_SIZE * abs(signal) / self.threshold,
                float(self.params.max_position + self.inventory),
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
