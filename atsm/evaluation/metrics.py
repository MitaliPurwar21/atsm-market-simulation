"""Evaluation metrics for the ATSM framework.

Implements financial performance metrics (Sharpe, Sortino, drawdown),
curriculum analysis (entropy, robustness gap), and aggregation utilities
for episode-level and summary-level evaluation.

Source: PLAN Part 9, lines 738-820; Part 14, Steps 29-31
"""

from __future__ import annotations

import logging
import math

import numpy as np
from numpy.typing import NDArray

from atsm.core.constants import ANNUALIZATION_FACTOR, RISK_FREE_RATE, SORTINO_MAR
from atsm.core.types import EpisodeMetrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual financial metrics
# ---------------------------------------------------------------------------


def annualized_sharpe(returns: NDArray) -> float:
    """Compute the annualized Sharpe ratio.

    Formula: (mean(r) - rf) / std(r) * sqrt(252)

    RISK_FREE_RATE is a per-step rate (same scale as the input returns).
    Both excess return and std are computed at per-step scale, then the
    ratio is annualized by multiplying by sqrt(252). If RISK_FREE_RATE
    is ever set to an annualized value, it must be converted to per-step
    first (divide by 252).

    Args:
        returns: Array of per-step portfolio returns.

    Returns:
        Annualized Sharpe ratio. Returns 0.0 for empty arrays or
        when the standard deviation is zero.
    """
    if len(returns) < 2:
        return 0.0
    std_r = float(np.std(returns, ddof=1))
    if std_r == 0.0:
        return 0.0
    mean_r = float(np.mean(returns)) - RISK_FREE_RATE
    return mean_r / std_r * ANNUALIZATION_FACTOR


def annualized_sortino(returns: NDArray, mar: float = SORTINO_MAR) -> float:
    """Compute the annualized Sortino ratio.

    Uses downside deviation (returns below the minimum acceptable return)
    instead of total standard deviation.

    Args:
        returns: Array of per-step portfolio returns.
        mar: Minimum acceptable return threshold.

    Returns:
        Annualized Sortino ratio. Returns 0.0 for empty arrays or
        when the downside standard deviation is zero.
    """
    if len(returns) < 2:
        return 0.0
    downside = np.minimum(returns - mar, 0.0)
    downside_std = float(np.sqrt(np.sum(downside ** 2) / (len(returns) - 1)))
    if downside_std == 0.0:
        return 0.0
    mean_r = float(np.mean(returns)) - mar
    return mean_r / downside_std * ANNUALIZATION_FACTOR


def max_drawdown(portfolio_values: NDArray) -> float:
    """Compute maximum drawdown as a fraction in [0, 1].

    Measures the largest peak-to-trough decline relative to the peak.

    Args:
        portfolio_values: Array of portfolio values over time.

    Returns:
        Maximum drawdown fraction. Returns 0.0 if fewer than 2 values.
    """
    if len(portfolio_values) < 2:
        return 0.0
    running_max = np.maximum.accumulate(portfolio_values)
    drawdowns = (running_max - portfolio_values) / np.where(
        running_max > 0.0, running_max, 1.0
    )
    return float(np.max(drawdowns))


def total_return(portfolio_values: NDArray) -> float:
    """Compute total return over the episode.

    Args:
        portfolio_values: Array of portfolio values over time.

    Returns:
        Fractional return (final - initial) / initial.
        Returns 0.0 if initial value is <= 0.
    """
    if len(portfolio_values) < 2:
        return 0.0
    initial = float(portfolio_values[0])
    if initial <= 0.0:
        return 0.0
    final = float(portfolio_values[-1])
    return (final - initial) / initial


def win_rate(episode_returns: NDArray) -> float:
    """Compute the fraction of positive returns.

    Args:
        episode_returns: Array of per-episode total returns.

    Returns:
        Fraction of returns that are strictly positive.
        Returns 0.0 for empty arrays.
    """
    if len(episode_returns) == 0:
        return 0.0
    return float(np.mean(episode_returns > 0.0))


# ---------------------------------------------------------------------------
# Curriculum and ablation metrics
# ---------------------------------------------------------------------------


def robustness_gap(
    normal_sharpes: NDArray,
    stress_sharpes: NDArray,
) -> float:
    """Compute the robustness gap between normal and stress conditions.

    Measures how much performance degrades under stress, normalized
    by the magnitude of normal performance.

    Args:
        normal_sharpes: Sharpe ratios from normal evaluation episodes.
        stress_sharpes: Sharpe ratios from stress evaluation episodes.

    Returns:
        (mean_normal - mean_stress) / max(|mean_normal|, 1e-8).
        Positive values indicate degradation under stress.
    """
    if len(normal_sharpes) == 0 or len(stress_sharpes) == 0:
        return 0.0
    mean_normal = float(np.mean(normal_sharpes))
    mean_stress = float(np.mean(stress_sharpes))
    denominator = max(abs(mean_normal), 1e-8)
    return (mean_normal - mean_stress) / denominator


def curriculum_entropy(config_vectors: NDArray) -> float:
    """Compute Shannon entropy over discretized curriculum configurations.

    Each dimension of the config vectors is independently discretized into
    10 bins and the per-dimension Shannon entropy is averaged.

    Args:
        config_vectors: Array of shape (num_configs, num_dims) representing
            curriculum configurations.

    Returns:
        Mean Shannon entropy across dimensions. Returns 0.0 for a
        single configuration.
    """
    if config_vectors.ndim == 1:
        config_vectors = config_vectors.reshape(1, -1)
    if config_vectors.shape[0] <= 1:
        return 0.0

    num_dims = config_vectors.shape[1]
    total_entropy = 0.0
    active_dims = 0

    for dim_idx in range(num_dims):
        col = config_vectors[:, dim_idx]
        col_min, col_max = float(np.min(col)), float(np.max(col))
        if col_max - col_min < 1e-12:
            # All values identical in this dimension -> zero entropy
            continue
        active_dims += 1
        # Discretize into 10 bins
        bins = np.linspace(col_min, col_max, 11)
        counts, _ = np.histogram(col, bins=bins)
        # Compute Shannon entropy
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        total_entropy -= float(np.sum(probs * np.log(probs)))

    return total_entropy / active_dims if active_dims > 0 else 0.0


def teacher_improvement_delta(
    teacher_sharpes: NDArray,
    no_teacher_sharpes: NDArray,
) -> float:
    """Compute the improvement delta from using the teacher.

    Args:
        teacher_sharpes: Sharpe ratios achieved with teacher curriculum.
        no_teacher_sharpes: Sharpe ratios achieved without teacher.

    Returns:
        mean(teacher_sharpes) - mean(no_teacher_sharpes).
    """
    if len(teacher_sharpes) == 0 or len(no_teacher_sharpes) == 0:
        return 0.0
    return float(np.mean(teacher_sharpes) - np.mean(no_teacher_sharpes))


# ---------------------------------------------------------------------------
# Episode-level aggregation
# ---------------------------------------------------------------------------


def compute_episode_metrics(
    portfolio_values: NDArray,
    step_returns: NDArray,
    num_trades: int,
    turnover: float = 0.0,
) -> EpisodeMetrics:
    """Wrap individual metrics into an EpisodeMetrics dataclass.

    Args:
        portfolio_values: Array of portfolio values over the episode.
        step_returns: Array of per-step returns.
        num_trades: Number of trades executed during the episode.
        turnover: Total portfolio turnover (L1 norm of weight changes).

    Returns:
        Populated EpisodeMetrics instance.
    """
    ep_sharpe = annualized_sharpe(step_returns)
    ep_sortino = annualized_sortino(step_returns)
    ep_max_dd = max_drawdown(portfolio_values)
    ep_total_return = total_return(portfolio_values)
    ep_win = ep_total_return > 0.0
    final_value = float(portfolio_values[-1]) if len(portfolio_values) > 0 else 0.0

    return EpisodeMetrics(
        sharpe=ep_sharpe,
        sortino=ep_sortino,
        max_drawdown=ep_max_dd,
        total_return=ep_total_return,
        win=ep_win,
        turnover=turnover,
        num_trades=num_trades,
        final_portfolio_value=final_value,
    )


def compute_evaluation_summary(
    episodes: list[EpisodeMetrics],
) -> dict[str, float]:
    """Aggregate metrics over multiple episodes into a summary dictionary.

    Computes mean and standard deviation for Sharpe, Sortino, max drawdown,
    and total return, plus the overall win rate.

    Args:
        episodes: List of EpisodeMetrics from evaluation runs.

    Returns:
        Dictionary with keys: sharpe_mean, sharpe_std, sortino_mean,
        sortino_std, max_drawdown_mean, max_drawdown_std,
        total_return_mean, total_return_std, win_rate.
    """
    if not episodes:
        logger.warning("compute_evaluation_summary called with empty episode list")
        return {
            "sharpe_mean": 0.0,
            "sharpe_std": 0.0,
            "sortino_mean": 0.0,
            "sortino_std": 0.0,
            "max_drawdown_mean": 0.0,
            "max_drawdown_std": 0.0,
            "total_return_mean": 0.0,
            "total_return_std": 0.0,
            "win_rate": 0.0,
        }

    sharpes = np.array([ep.sharpe for ep in episodes])
    sortinos = np.array([ep.sortino for ep in episodes])
    drawdowns = np.array([ep.max_drawdown for ep in episodes])
    returns = np.array([ep.total_return for ep in episodes])
    wins = np.array([1.0 if ep.win else 0.0 for ep in episodes])

    return {
        "sharpe_mean": float(np.mean(sharpes)),
        "sharpe_std": float(np.std(sharpes, ddof=1)),
        "sortino_mean": float(np.mean(sortinos)),
        "sortino_std": float(np.std(sortinos, ddof=1)),
        "max_drawdown_mean": float(np.mean(drawdowns)),
        "max_drawdown_std": float(np.std(drawdowns, ddof=1)),
        "total_return_mean": float(np.mean(returns)),
        "total_return_std": float(np.std(returns, ddof=1)),
        "win_rate": float(np.mean(wins)),
    }
