"""Portfolio constraint projection: iterative clamp-and-rescale.

Projects raw weights onto the feasible portfolio simplex:
    1. w_i >= 0 for all i (no short selling)
    2. sum(w) = 1.0 (fully invested)
    3. w_i <= 0.30 for each stock (diversification)
    4. w_cash >= 0.05 (liquidity buffer)

The projection is applied as a post-processing step after the policy
network output. Gradients do NOT flow through the projection — the PPO
surrogate objective differentiates through logits -> log_prob directly.

Source: PLAN Part 5, lines 432-449
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.core.constants import (
    CONSTRAINT_CONVERGENCE_TOL,
    CONSTRAINT_MAX_ITERATIONS,
    MAX_SINGLE_ASSET_WEIGHT,
    MIN_CASH_WEIGHT,
    MIN_WEIGHT,
)

logger = logging.getLogger(__name__)


def project_weights(
    raw_weights: NDArray[np.float64],
    num_assets: int = 5,
) -> NDArray[np.float64]:
    """Project raw weights onto the feasible portfolio simplex.

    Iterative clamp-and-rescale: cap stocks at 30%, floor cash at 5%,
    then rescale only unclamped dimensions to make sum = 1.0. Handles
    the edge case where capped stocks alone exceed 100% by proportionally
    reducing all stock weights.

    Args:
        raw_weights: Unconstrained weights, shape (num_assets + 1,).
        num_assets: Number of stock assets (cash is the last element).

    Returns:
        Projected weights summing to 1.0, shape (num_assets + 1,).
    """
    w = np.clip(raw_weights, 0.0, None).astype(np.float64).copy()
    cash_idx = num_assets

    for _ in range(CONSTRAINT_MAX_ITERATIONS):
        clamped = np.zeros(len(w), dtype=bool)

        # Constraint 3: cap each stock weight at 30%
        for i in range(num_assets):
            if w[i] > MAX_SINGLE_ASSET_WEIGHT:
                w[i] = MAX_SINGLE_ASSET_WEIGHT
                clamped[i] = True

        # Constraint 4: minimum cash at 5%
        if w[cash_idx] < MIN_CASH_WEIGHT:
            w[cash_idx] = MIN_CASH_WEIGHT
            clamped[cash_idx] = True

        total = float(np.sum(w))
        if abs(total - 1.0) < CONSTRAINT_CONVERGENCE_TOL:
            break

        clamped_sum = float(np.sum(w[clamped]))
        target_sum = 1.0 - clamped_sum

        if target_sum < 0.0:
            # Capped stocks alone exceed budget (e.g. 5 * 0.30 = 1.50).
            # Proportionally reduce all stock weights to fit within
            # 1.0 - MIN_CASH_WEIGHT, then set cash to its floor.
            stock_sum = float(np.sum(w[:num_assets]))
            budget_for_stocks = 1.0 - MIN_CASH_WEIGHT
            if stock_sum > 1e-12:
                w[:num_assets] *= budget_for_stocks / stock_sum
            else:
                w[:num_assets] = budget_for_stocks / num_assets
            w[cash_idx] = MIN_CASH_WEIGHT
            break

        unclamped_mask = ~clamped
        unclamped_sum = float(np.sum(w[unclamped_mask]))

        if unclamped_sum > 1e-12:
            w[unclamped_mask] *= target_sum / unclamped_sum
        else:
            # All dimensions clamped — assign residual to cash
            w[cash_idx] = max(MIN_CASH_WEIGHT, w[cash_idx] + (1.0 - total))

    # Final safety: numerical floor then renormalize
    w = np.clip(w, MIN_WEIGHT, None)
    final_total = float(np.sum(w))
    if final_total > 1e-12:
        w = w / final_total

    return w


# Legacy alias for existing call sites
project_weights_numpy = project_weights


def project_weights_torch(
    raw_weights: torch.Tensor,
    num_assets: int = 5,
) -> torch.Tensor:
    """Torch-compatible wrapper over project_weights (numpy).

    Converts tensor to numpy, projects, returns a new tensor on the same
    device. Gradients do NOT flow through this function — the PPO gradient
    path is logits -> log_softmax -> log_prob -> loss, which never touches
    the projected weights.

    Args:
        raw_weights: Tensor shape (batch, num_assets + 1) or (num_assets + 1,).
        num_assets: Number of stock assets.

    Returns:
        Projected weights, same shape and device as input.
    """
    device = raw_weights.device
    w_np = raw_weights.detach().cpu().numpy()

    if w_np.ndim == 1:
        projected = project_weights(w_np, num_assets=num_assets)
        return torch.tensor(projected, dtype=torch.float32, device=device)

    # Batched: project each row independently
    projected = np.stack(
        [project_weights(row, num_assets=num_assets) for row in w_np],
        axis=0,
    )
    return torch.tensor(projected, dtype=torch.float32, device=device)


def verify_constraints(
    weights: NDArray[np.float64],
    num_assets: int = 5,
) -> dict[str, bool]:
    """Check whether weights satisfy all 4 portfolio constraints.

    Args:
        weights: Portfolio weights, shape (num_assets + 1,).
        num_assets: Number of stock assets.

    Returns:
        Dict with pass/fail for each constraint.
    """
    return {
        "no_short": bool(np.all(weights >= -1e-8)),
        "sum_to_one": bool(abs(float(np.sum(weights)) - 1.0) < 1e-6),
        "max_stock": bool(
            np.all(weights[:num_assets] <= MAX_SINGLE_ASSET_WEIGHT + 1e-6)
        ),
        "min_cash": bool(weights[num_assets] >= MIN_CASH_WEIGHT - 1e-6),
    }
