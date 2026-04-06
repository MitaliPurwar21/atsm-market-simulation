"""Evaluation runner: orchestrates baselines x scenarios and builds results table.

Runs every baseline strategy across normal and stress scenarios, collects
EpisodeMetrics per episode, and aggregates into a polars DataFrame for
paper-ready comparison tables.

Pipeline:
    1. For each (baseline, scenario) pair:
       a. Construct environment from scenario config
       b. Run N episodes with different seeds
       c. Collect EpisodeMetrics per episode
    2. Aggregate into polars DataFrame with mean/std per metric
    3. Compute robustness gap per baseline (normal vs stress)

Source: PLAN Part 9, lines 788-820; Part 14, Step 32
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from atsm.core.constants import EVAL_SEEDS
from atsm.core.types import AgentConfig, EpisodeMetrics, MarketConfig
from atsm.evaluation.baselines import BaselineStrategy, get_all_baselines
from atsm.evaluation.metrics import (
    annualized_sharpe,
    annualized_sortino,
    compute_episode_metrics,
    compute_evaluation_summary,
    max_drawdown,
    robustness_gap,
    total_return,
)
from atsm.evaluation.stress import StressScenario, get_all_stress_scenarios

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single episode runner (no env dependency — works with synthetic data too)
# ---------------------------------------------------------------------------


def run_baseline_episode(
    strategy: BaselineStrategy,
    observations: list[NDArray[np.float64]],
    portfolio_values: NDArray[np.float64],
) -> EpisodeMetrics:
    """Run a baseline strategy on a sequence of observations.

    This is env-agnostic: given pre-recorded observations and portfolio
    values, it runs the strategy and computes metrics. Used for both
    live evaluation (with real env) and offline replay.

    Args:
        strategy: Baseline strategy to evaluate.
        observations: List of observation vectors, one per step.
        portfolio_values: Array of portfolio values (length = len(observations) + 1,
            including initial value).

    Returns:
        EpisodeMetrics for this episode.
    """
    strategy.reset()

    total_turnover = 0.0
    prev_weights: NDArray[np.float64] | None = None
    num_trades = 0

    for obs in observations:
        weights = strategy.get_weights(obs)
        if prev_weights is not None:
            turnover = float(np.sum(np.abs(weights - prev_weights)))
            total_turnover += turnover
            if turnover > 0.01:
                num_trades += 1
        prev_weights = weights.copy()

    step_returns = np.diff(portfolio_values) / np.where(
        portfolio_values[:-1] > 0, portfolio_values[:-1], 1.0
    )

    return compute_episode_metrics(
        portfolio_values=portfolio_values,
        step_returns=step_returns,
        num_trades=num_trades,
        turnover=total_turnover,
    )


# ---------------------------------------------------------------------------
# Synthetic episode generator (for testing without full env)
# ---------------------------------------------------------------------------


def generate_synthetic_episode(
    num_steps: int = 1000,
    num_assets: int = 5,
    initial_value: float = 1_000_000.0,
    drift: float = 0.0001,
    volatility: float = 0.002,
    seed: int = 42,
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """Generate synthetic observations and portfolio values for testing.

    Creates realistic-looking market observations with proper price
    histories and a random-walk portfolio value series.

    Args:
        num_steps: Number of timesteps in the episode.
        num_assets: Number of tradeable assets.
        initial_value: Starting portfolio value.
        drift: Per-step drift for GBM price simulation.
        volatility: Per-step volatility for GBM price simulation.
        seed: Random seed.

    Returns:
        Tuple of (observations, portfolio_values):
            observations: List of 769-dim observation vectors.
            portfolio_values: Array of length num_steps + 1.
    """
    from atsm.core.types import PER_ASSET_DIM, PER_ASSET_L2_BOOK, STUDENT_OBS_DIM

    rng = np.random.default_rng(seed)
    obs_dim = STUDENT_OBS_DIM

    # Simulate asset prices via GBM
    prices = np.zeros((num_steps + 1, num_assets), dtype=np.float64)
    prices[0] = 100.0
    for t in range(num_steps):
        z = rng.standard_normal(num_assets)
        prices[t + 1] = prices[t] * np.exp(
            (drift - 0.5 * volatility**2) + volatility * z
        )

    # Simulate portfolio value (equal-weight tracking)
    returns_per_step = np.mean(np.diff(prices, axis=0) / prices[:-1], axis=1)
    portfolio_values = np.zeros(num_steps + 1, dtype=np.float64)
    portfolio_values[0] = initial_value
    for t in range(num_steps):
        portfolio_values[t + 1] = portfolio_values[t] * (1.0 + returns_per_step[t])

    # Build observations
    observations: list[NDArray[np.float64]] = []
    for t in range(num_steps):
        obs = rng.standard_normal(obs_dim).astype(np.float64)
        # Fill in price history for each asset
        for i in range(num_assets):
            offset = i * PER_ASSET_DIM + PER_ASSET_L2_BOOK
            start = max(0, t + 1 - 50)
            history = prices[start : t + 1, i]
            # Pad with first price if not enough history
            if len(history) < 50:
                pad = np.full(50 - len(history), prices[0, i], dtype=np.float64)
                history = np.concatenate([pad, history])
            obs[offset : offset + 50] = history
        observations.append(obs)

    return observations, portfolio_values


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------


def evaluate_all_baselines(
    baselines: list[BaselineStrategy] | None = None,
    scenarios: list[StressScenario] | None = None,
    seeds: list[int] | None = None,
    num_steps: int = 1000,
) -> pl.DataFrame:
    """Run all baselines across normal + stress scenarios and return results.

    For each (baseline, scenario, seed) triple, generates a synthetic
    episode, runs the baseline, and collects metrics. Results are returned
    as a polars DataFrame with one row per (baseline, scenario, seed).

    In production, replace generate_synthetic_episode with real env rollouts.

    Args:
        baselines: List of strategies. Defaults to get_all_baselines().
        scenarios: List of stress scenarios. Defaults to get_all_stress_scenarios().
        seeds: Evaluation seeds. Defaults to EVAL_SEEDS.
        num_steps: Steps per synthetic episode.

    Returns:
        polars DataFrame with columns: baseline, scenario, seed,
        sharpe, sortino, max_drawdown, total_return, win, turnover,
        num_trades, final_portfolio_value.
    """
    if baselines is None:
        baselines = get_all_baselines()
    if scenarios is None:
        scenarios = get_all_stress_scenarios()
    if seeds is None:
        seeds = EVAL_SEEDS

    rows: list[dict[str, Any]] = []

    # --- Normal scenario ---
    for baseline in baselines:
        for seed in seeds:
            observations, portfolio_values = generate_synthetic_episode(
                num_steps=num_steps, seed=seed,
            )
            metrics = run_baseline_episode(baseline, observations, portfolio_values)

            rows.append({
                "baseline": baseline.name,
                "scenario": "normal",
                "seed": seed,
                **asdict(metrics),
            })

        logger.debug("Evaluated %s on normal scenario", baseline.name)

    # --- Stress scenarios ---
    for scenario in scenarios:
        for baseline in baselines:
            for seed in seeds:
                observations, portfolio_values = generate_synthetic_episode(
                    num_steps=num_steps,
                    volatility=max(scenario.market_config.volatilities),
                    drift=scenario.market_config.drifts[0],
                    seed=seed,
                )
                metrics = run_baseline_episode(baseline, observations, portfolio_values)

                rows.append({
                    "baseline": baseline.name,
                    "scenario": scenario.name,
                    "seed": seed,
                    **asdict(metrics),
                })

        logger.debug("Evaluated all baselines on %s", scenario.name)

    return pl.DataFrame(rows)


def build_summary_table(results: pl.DataFrame) -> pl.DataFrame:
    """Aggregate per-episode results into mean/std summary per (baseline, scenario).

    Args:
        results: Raw results DataFrame from evaluate_all_baselines.

    Returns:
        polars DataFrame with columns: baseline, scenario,
        sharpe_mean, sharpe_std, sortino_mean, sortino_std,
        max_drawdown_mean, max_drawdown_std, total_return_mean,
        total_return_std, win_rate, turnover_mean.
    """
    return (
        results.group_by(["baseline", "scenario"])
        .agg(
            pl.col("sharpe").mean().alias("sharpe_mean"),
            pl.col("sharpe").std().alias("sharpe_std"),
            pl.col("sortino").mean().alias("sortino_mean"),
            pl.col("sortino").std().alias("sortino_std"),
            pl.col("max_drawdown").mean().alias("max_drawdown_mean"),
            pl.col("max_drawdown").std().alias("max_drawdown_std"),
            pl.col("total_return").mean().alias("total_return_mean"),
            pl.col("total_return").std().alias("total_return_std"),
            pl.col("win").cast(pl.Float64).mean().alias("win_rate"),
            pl.col("turnover").mean().alias("turnover_mean"),
        )
        .sort(["scenario", "sharpe_mean"], descending=[False, True])
    )


def build_robustness_table(results: pl.DataFrame) -> pl.DataFrame:
    """Compute robustness gap per baseline: (normal_sharpe - stress_sharpe) / |normal|.

    Args:
        results: Raw results DataFrame from evaluate_all_baselines.

    Returns:
        polars DataFrame with columns: baseline, normal_sharpe_mean,
        stress_sharpe_mean, robustness_gap.
    """
    normal = (
        results.filter(pl.col("scenario") == "normal")
        .group_by("baseline")
        .agg(pl.col("sharpe").mean().alias("normal_sharpe_mean"))
    )

    stress = (
        results.filter(pl.col("scenario") != "normal")
        .group_by("baseline")
        .agg(pl.col("sharpe").mean().alias("stress_sharpe_mean"))
    )

    return (
        normal.join(stress, on="baseline", how="left")
        .with_columns(
            (
                (pl.col("normal_sharpe_mean") - pl.col("stress_sharpe_mean"))
                / pl.col("normal_sharpe_mean").abs().clip(1e-8)
            ).alias("robustness_gap")
        )
        .sort("robustness_gap")
    )


def build_head_to_head_table(results: pl.DataFrame) -> pl.DataFrame:
    """Build a head-to-head comparison table: every metric for every baseline.

    Filters to normal scenario only and pivots for a clean paper table.

    Args:
        results: Raw results DataFrame from evaluate_all_baselines.

    Returns:
        polars DataFrame with one row per baseline, columns for each metric.
    """
    return (
        results.filter(pl.col("scenario") == "normal")
        .group_by("baseline")
        .agg(
            pl.col("sharpe").mean().alias("sharpe"),
            pl.col("sortino").mean().alias("sortino"),
            pl.col("max_drawdown").mean().alias("max_drawdown"),
            pl.col("total_return").mean().alias("total_return"),
            pl.col("win").cast(pl.Float64).mean().alias("win_rate"),
            pl.col("turnover").mean().alias("turnover"),
        )
        .sort("sharpe", descending=True)
    )
