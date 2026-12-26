"""Evaluate strategies on the live market environment.

Every strategy trades in the same simulated markets: for a given scenario and
seed, all strategies face the same price process, regimes and agent population.
Results therefore reflect what each strategy earned, and differences can be
tested as paired comparisons.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import polars as pl

from atsm.core.constants import EVAL_SEEDS
from atsm.core.types import AgentConfig, EpisodeMetrics, MarketConfig, TeacherType
from atsm.envs.market_env import MultiAssetMarketEnv
from atsm.evaluation.baselines import (
    STUDENT_LABELS,
    BaselineStrategy,
    get_all_baselines,
)
from atsm.evaluation.metrics import compute_episode_metrics
from atsm.evaluation.statistical import paired_ttest
from atsm.evaluation.stress import StressScenario, get_all_stress_scenarios

logger = logging.getLogger(__name__)

# Weight changes below this size do not count as a trade.
_TRADE_THRESHOLD = 0.01


def run_episode(
    strategy: BaselineStrategy,
    market_config: MarketConfig,
    agent_configs: list[AgentConfig],
    seed: int,
) -> EpisodeMetrics:
    """Let a strategy trade one full episode and measure the outcome.

    Turnover is computed from the weights actually held, so orders that the
    book could not fill do not count.

    Args:
        strategy: Strategy to evaluate.
        market_config: Market the episode runs in.
        agent_configs: Background agent population.
        seed: Seed for prices, regimes and agents.

    Returns:
        Metrics of the episode.
    """
    env = MultiAssetMarketEnv(
        config=market_config, agent_configs=agent_configs, seed=seed
    )
    obs, info = env.reset(seed=seed)
    strategy.reset()

    values = [float(info["portfolio_value"])]
    weights = info["weights"]
    turnover = 0.0
    num_trades = 0
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(strategy.get_weights(obs))
        values.append(float(info["portfolio_value"]))
        change = float(np.sum(np.abs(info["weights"] - weights)))
        turnover += change
        num_trades += change > _TRADE_THRESHOLD
        weights = info["weights"]
        done = terminated or truncated

    portfolio_values = np.array(values)
    return compute_episode_metrics(
        portfolio_values=portfolio_values,
        step_returns=np.diff(portfolio_values) / portfolio_values[:-1],
        num_trades=num_trades,
        turnover=turnover,
    )


def _run_job(
    job: tuple[BaselineStrategy, StressScenario, list[int]],
) -> list[dict[str, Any]]:
    """Run one strategy in one scenario over all seeds."""
    strategy, scenario, seeds = job
    return [
        {
            "baseline": strategy.name,
            "train_seed": strategy.train_seed,
            "scenario": scenario.name,
            "seed": seed,
            **asdict(
                run_episode(
                    strategy, scenario.market_config, scenario.agent_configs, seed
                )
            ),
        }
        for seed in seeds
    ]


def _init_worker() -> None:
    """Give each worker process a single torch thread."""
    import torch

    import atsm.agents.zoo  # noqa: F401  (registers the agent types)

    torch.set_num_threads(1)
    logging.getLogger("atsm").setLevel(logging.ERROR)


def evaluate_strategies(
    strategies: list[BaselineStrategy] | None = None,
    scenarios: list[StressScenario] | None = None,
    seeds: list[int] | None = None,
    num_steps: int = 1000,
    normal_market: MarketConfig | None = None,
    normal_agents: list[AgentConfig] | None = None,
    workers: int = 1,
) -> pl.DataFrame:
    """Evaluate strategies in the normal market and in every stress scenario.

    Args:
        strategies: Strategies to compare. Defaults to all baselines.
        scenarios: Stress scenarios. Defaults to all of them.
        seeds: Evaluation seeds. These must not overlap with the seeds used
            for training episodes. Defaults to EVAL_SEEDS.
        num_steps: Length of each episode.
        normal_market: Market for the "normal" scenario.
        normal_agents: Agent population for the "normal" scenario.
        workers: Number of processes.

    Returns:
        One row per strategy, scenario and seed.
    """
    import atsm.agents.zoo  # noqa: F401  (registers the agent types)

    if strategies is None:
        strategies = get_all_baselines()
    if scenarios is None:
        scenarios = get_all_stress_scenarios()
    if seeds is None:
        seeds = EVAL_SEEDS

    normal = StressScenario(
        name="normal",
        description="Market configuration of the experiment",
        market_config=normal_market or MarketConfig(),
        agent_configs=normal_agents or [],
    )
    markets = [
        replace(s, market_config=replace(s.market_config, episode_length=num_steps))
        for s in [normal, *scenarios]
    ]
    jobs = [(strategy, market, seeds) for market in markets for strategy in strategies]

    rows: list[dict[str, Any]] = []

    def collect(results: Iterable[list[dict[str, Any]]]) -> None:
        for i, result in enumerate(results, start=1):
            rows.extend(result)
            logger.info(
                "[%d/%d] %s in %s",
                i, len(jobs), result[0]["baseline"], result[0]["scenario"],
            )

    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
            collect(pool.map(_run_job, jobs))
    else:
        collect(map(_run_job, jobs))

    return pl.DataFrame(rows, schema_overrides={"train_seed": pl.Int64})


def build_summary_table(results: pl.DataFrame) -> pl.DataFrame:
    """Aggregate per-episode results into mean/std summary per (baseline, scenario).

    Args:
        results: Raw results DataFrame from evaluate_strategies.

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
        results: Raw results DataFrame from evaluate_strategies.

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
        results: Raw results DataFrame from evaluate_strategies.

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


def compare_conditions(results: pl.DataFrame) -> pl.DataFrame:
    """Test whether the learned teacher beats the other training conditions.

    The unit of analysis is the training seed. Evaluation episodes of one
    trained student are repeated measurements of the same model, so they are
    averaged first; treating them as independent would overstate significance.

    Args:
        results: Raw results from evaluate_strategies.

    Returns:
        One row per comparison and market type. The p-value and confidence
        interval are null when fewer than two training seeds are available.
    """
    schema = {
        "comparison": pl.String,
        "market": pl.String,
        "train_seeds": pl.Int64,
        "sharpe_diff": pl.Float64,
        "ci_lower": pl.Float64,
        "ci_upper": pl.Float64,
        "p_value": pl.Float64,
    }
    per_run = (
        results.filter(pl.col("train_seed").is_not_null())
        .with_columns(
            pl.when(pl.col("scenario") == "normal")
            .then(pl.lit("normal"))
            .otherwise(pl.lit("stress"))
            .alias("market")
        )
        .group_by("baseline", "market", "train_seed")
        .agg(pl.col("sharpe").mean())
    )
    teacher = per_run.filter(pl.col("baseline") == STUDENT_LABELS[TeacherType.PPO])

    rows = []
    for other in (TeacherType.NONE, TeacherType.RANDOM):
        paired = teacher.join(
            per_run.filter(pl.col("baseline") == STUDENT_LABELS[other]),
            on=["market", "train_seed"],
            suffix="_other",
        )
        for market in ("normal", "stress"):
            pairs = paired.filter(pl.col("market") == market)
            if pairs.is_empty():
                continue
            a = pairs["sharpe"].to_numpy()
            b = pairs["sharpe_other"].to_numpy()
            test = paired_ttest(a, b) if len(a) >= 2 else None
            rows.append({
                "comparison": f"ppo vs. {other.value}",
                "market": market,
                "train_seeds": len(a),
                "sharpe_diff": float(np.mean(a - b)),
                "ci_lower": test.ci_lower if test else None,
                "ci_upper": test.ci_upper if test else None,
                "p_value": test.p_value if test else None,
            })
    return pl.DataFrame(rows, schema=schema)
