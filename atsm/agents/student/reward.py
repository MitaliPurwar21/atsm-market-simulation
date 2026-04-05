"""Student reward module: DSR + turnover penalty + drawdown penalty.

Computes the per-step reward signal for the student agent:
    r_t = DSR_t - lambda_turnover * turnover_t - lambda_drawdown * drawdown_penalty_t

Component 1 — Differential Sharpe Ratio (Moody & Saffell, 2001):
    Incrementally estimates the Sharpe ratio gradient using EMA statistics.

Component 2 — Turnover Penalty:
    L1 norm of weight changes, discourages excessive rebalancing.

Component 3 — Drawdown Penalty:
    Quadratic penalty when drawdown exceeds a threshold (8%).

Source: PLAN Part 5, lines 460-485
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from atsm.core.constants import (
    DRAWDOWN_PENALTY_LAMBDA,
    DRAWDOWN_THRESHOLD,
    DSR_A0,
    DSR_B0,
    DSR_DENOMINATOR_CLAMP,
    DSR_ETA,
    TURNOVER_PENALTY_LAMBDA,
)


class RewardCalculator:
    """Computes the student's per-step reward.

    Tracks running EMA statistics for DSR and peak portfolio value
    for drawdown. Must be reset at the start of each episode.

    Attributes:
        dsr_A: EMA of returns.
        dsr_B: EMA of squared returns.
        peak_value: Peak portfolio value so far this episode.
        prev_value: Portfolio value from previous step.
        prev_weights: Portfolio weights from previous step.
    """

    def __init__(self, num_assets: int = 5) -> None:
        """Initialize the reward calculator.

        Args:
            num_assets: Number of assets (excluding cash). Total weights
                dimension is num_assets + 1.
        """
        self._num_assets = num_assets
        self._action_dim = num_assets + 1
        self.reset(initial_value=1_000_000.0)

    def reset(self, initial_value: float) -> None:
        """Reset for a new episode.

        Args:
            initial_value: Starting portfolio value.
        """
        self.dsr_A: float = DSR_A0
        self.dsr_B: float = DSR_B0
        self.peak_value: float = initial_value
        self.prev_value: float = initial_value
        self.prev_weights: NDArray[np.float64] = np.zeros(
            self._action_dim, dtype=np.float64
        )
        self.prev_weights[-1] = 1.0  # start fully in cash

    def compute(
        self,
        portfolio_value: float,
        current_weights: NDArray[np.float64],
    ) -> tuple[float, dict[str, float]]:
        """Compute the reward for this step.

        Args:
            portfolio_value: Current portfolio value.
            current_weights: Current portfolio weights, shape (num_assets + 1,).

        Returns:
            Tuple of (reward, components_dict):
                reward: Total scalar reward.
                components_dict: Breakdown for logging (dsr, turnover, drawdown).
        """
        # Per-step return
        if self.prev_value > 0:
            R_t = (portfolio_value - self.prev_value) / self.prev_value
        else:
            R_t = 0.0

        # --- Component 1: Differential Sharpe Ratio ---
        dsr = self._compute_dsr(R_t)

        # --- Component 2: Turnover Penalty ---
        turnover = float(np.sum(np.abs(current_weights - self.prev_weights)))

        # --- Component 3: Drawdown Penalty ---
        self.peak_value = max(self.peak_value, portfolio_value)
        drawdown_penalty = self._compute_drawdown_penalty(portfolio_value)

        # Total reward
        reward = (
            dsr
            - TURNOVER_PENALTY_LAMBDA * turnover
            - DRAWDOWN_PENALTY_LAMBDA * drawdown_penalty
        )

        # Update state for next step
        self.prev_value = portfolio_value
        self.prev_weights = current_weights.copy()

        return reward, {
            "dsr": dsr,
            "turnover": turnover,
            "drawdown_penalty": drawdown_penalty,
            "return": R_t,
            "drawdown": (
                (self.peak_value - portfolio_value) / self.peak_value
                if self.peak_value > 0
                else 0.0
            ),
        }

    def _compute_dsr(self, R_t: float) -> float:
        """Compute the Differential Sharpe Ratio for this step.

        Formula (Moody & Saffell, 2001):
            A_t = A_{t-1} + eta * (R_t - A_{t-1})
            B_t = B_{t-1} + eta * (R_t^2 - B_{t-1})
            DSR_t = (B_{t-1} * (R_t - A_{t-1}) - 0.5 * A_{t-1} * (R_t^2 - B_{t-1}))
                    / (B_{t-1} - A_{t-1}^2)^{3/2}

        Source: PLAN Part 5, lines 463-472

        Args:
            R_t: Per-step return.

        Returns:
            DSR value (0 if insufficient data).
        """
        A_prev = self.dsr_A
        B_prev = self.dsr_B

        # Update EMAs
        self.dsr_A = A_prev + DSR_ETA * (R_t - A_prev)
        self.dsr_B = B_prev + DSR_ETA * (R_t**2 - B_prev)

        # Compute DSR using PREVIOUS EMA values
        denominator = B_prev - A_prev**2
        if denominator <= DSR_DENOMINATOR_CLAMP:
            return 0.0

        dsr = float(
            (B_prev * (R_t - A_prev) - 0.5 * A_prev * (R_t**2 - B_prev))
            / (denominator**1.5)
        )

        return dsr

    def _compute_drawdown_penalty(self, portfolio_value: float) -> float:
        """Compute quadratic drawdown penalty.

        penalty = max(0, drawdown - threshold)^2

        Source: PLAN Part 5, lines 479-484

        Args:
            portfolio_value: Current portfolio value.

        Returns:
            Drawdown penalty (0 if drawdown < threshold).
        """
        if self.peak_value <= 0:
            return 0.0

        drawdown = (self.peak_value - portfolio_value) / self.peak_value
        excess = max(0.0, drawdown - DRAWDOWN_THRESHOLD)
        return excess**2
