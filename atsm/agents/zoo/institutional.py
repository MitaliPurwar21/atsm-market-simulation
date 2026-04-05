"""Institutional investor agent using TWAP execution strategy.

Strategy per PLAN Part 4, lines 312-322:
    At episode start, assigned hidden target (e.g., +5000 or -3000 shares)
    TWAP slicing: per_step_target = remaining_target / remaining_steps
    Limit orders at mid +/- 1 tick
    Adaptive: if rolling volatility > 2x average, halve per-step target
    Never reveals remaining target

Aggressiveness: target_shares = base_target * (1 + aggressiveness)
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
    InstitutionalParams,
    Order,
    OrderSide,
)


@register_agent("institutional")
class InstitutionalInvestor(BaseZooAgent):
    """TWAP institutional investor with adaptive execution.

    Executes a large hidden target position over the episode using
    Time-Weighted Average Price (TWAP) slicing. Adaptively reduces
    execution rate during periods of high volatility.

    Attributes:
        params: InstitutionalParams (target shares, vol adaptation).
        target_shares: Total shares to acquire/dispose (positive=buy, negative=sell).
        remaining_target: Shares still needed to reach target.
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
        """Initialize the institutional investor.

        Args:
            agent_id: Unique identifier.
            agent_type: Should be AgentType.INSTITUTIONAL.
            config: Agent configuration with InstitutionalParams.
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

        if isinstance(config.params, InstitutionalParams):
            self.params = config.params
        else:
            self.params = InstitutionalParams()

        # Target shares scaled by aggressiveness
        # Source: PLAN Part 4, line 319
        base = self.params.base_target_shares * (1.0 + self.aggressiveness)
        # Randomly assign buy or sell direction at init
        self.target_shares: float = base if self.rng.random() < 0.5 else -base
        self.remaining_target: float = self.target_shares

        # Track rolling volatility for adaptive pacing
        self._vol_history: list[float] = []

    def _compute_orders(self) -> list[Order]:
        """Compute TWAP slice for this step.

        Returns:
            List with 0 or 1 orders.

        Source: PLAN Part 4, lines 315-318
        """
        if abs(self.remaining_target) < 1.0:
            return []

        # TWAP slice: remaining / remaining_steps
        steps_left = self._remaining_steps()
        per_step = self.remaining_target / steps_left

        # Adaptive: halve target if volatility is high
        # Source: PLAN Part 4, lines 317-318
        if self.params.volatility_adaptive and len(self._vol_history) > 5:
            current_vol = self._vol_history[-1]
            # Rolling average over last 20 entries, not cumulative episode mean
            avg_vol = float(np.mean(self._vol_history[-20:]))
            if avg_vol > 0 and current_vol > self.params.volatility_threshold * avg_vol:
                per_step *= 0.5

        mid = self._get_mid()
        quantity = abs(per_step)
        quantity = max(quantity, 1.0)

        if per_step > 0:
            # Need to buy
            return [
                self._make_limit_order(
                    side=OrderSide.BUY,
                    price=mid + self.tick_size,
                    quantity=quantity,
                )
            ]
        else:
            # Need to sell
            return [
                self._make_limit_order(
                    side=OrderSide.SELL,
                    price=mid - self.tick_size,
                    quantity=quantity,
                )
            ]

    def observe(self, state: np.ndarray) -> None:
        """Store observation and update volatility tracking.

        Args:
            state: 155-dim zoo observation vector.
        """
        super().observe(state)

        # Track rolling volatility for adaptive pacing
        prices = self._get_price_history(length=20)
        vol = self._compute_rolling_volatility(prices, window=20)
        self._vol_history.append(vol)

    def update(self, reward: float, done: bool) -> None:
        """Update remaining target based on inventory changes.

        Args:
            reward: Not used by institutional agent.
            done: Whether episode ended.
        """
        # Remaining target = original target - shares acquired so far
        self.remaining_target = self.target_shares - self.inventory

    def _on_reset(self) -> None:
        """Reset with a new random target direction."""
        base = self.params.base_target_shares * (1.0 + self.aggressiveness)
        self.target_shares = base if self.rng.random() < 0.5 else -base
        self.remaining_target = self.target_shares
        self._vol_history.clear()
