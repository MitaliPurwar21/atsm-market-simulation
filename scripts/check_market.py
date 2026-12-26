#!/usr/bin/env python3
"""Check that the simulated market is sound before training in it.

1. Traded prices follow the fundamental price on every asset.
2. An equal-weight portfolio loses money in a permanent crisis.
3. Buying barely moves prices when the fundamental price has no drift.
4. Holding only cash earns exactly zero.

Usage:
    python scripts/check_market.py --config configs/mac.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import atsm.agents.zoo  # noqa: F401  (registers the agent types)
from atsm.configs.loader import load_config
from atsm.core.types import AgentConfig, MarketConfig, Regime, RegimeConfig
from atsm.envs.market_env import MultiAssetMarketEnv

# Thresholds. Gaps and price impact are relative to the price level.
MAX_MEAN_GAP = 0.01
MIN_CORRELATION = 0.9
MAX_IMPACT = 0.01


def simulate(
    market: MarketConfig,
    agents: list[AgentConfig],
    weights: NDArray[np.float64],
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Hold target weights for one episode.

    Returns:
        Traded prices and fundamental prices, both (steps, assets), and
        portfolio values (steps + 1).
    """
    env = MultiAssetMarketEnv(market, agent_configs=agents, seed=seed)
    _, info = env.reset(seed=seed)
    traded, fundamental, values = [], [], [info["portfolio_value"]]
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(weights)
        traded.append(info["mid_prices"])
        fundamental.append(info["fundamental_prices"])
        values.append(info["portfolio_value"])
        done = terminated or truncated
    return np.array(traded), np.array(fundamental), np.array(values)


def main() -> int:
    """Run the four checks. Returns 0 if all of them pass."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--num-steps", type=int, default=1000)
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    config = load_config(args.config)
    market = replace(config.market, episode_length=args.num_steps)
    n = market.num_assets
    stay_in_crisis = np.zeros((3, 3))
    stay_in_crisis[:, int(Regime.CRISIS)] = 1.0
    crisis = replace(
        market,
        regime=RegimeConfig(
            initial=Regime.CRISIS, transition_probs=stay_in_crisis
        ),
    )
    no_drift = replace(market, drifts=[0.0] * n)
    cash = np.eye(n + 1)[n]
    equal = np.full(n + 1, 1.0 / (n + 1))
    seeds = [2_000_001 + i for i in range(args.episodes)]
    passed = []

    def report(name: str, ok: bool, detail: str) -> None:
        passed.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}\n      {detail}")

    for name, m in (("normal", market), ("permanent crisis", crisis)):
        gaps, correlations = [], []
        for seed in seeds:
            traded, fundamental, _ = simulate(m, config.agents, equal, seed)
            gaps.append(np.abs(traded / fundamental - 1.0).mean(axis=0))
            correlations.append([
                np.corrcoef(traded[:, i], fundamental[:, i])[0, 1] for i in range(n)
            ])
        gap, corr = np.mean(gaps, axis=0), np.mean(correlations, axis=0)
        report(
            f"Traded prices follow fundamentals ({name})",
            bool(gap.max() < MAX_MEAN_GAP and corr.min() > MIN_CORRELATION),
            f"mean gap by asset {np.round(100 * gap, 2)} %, "
            f"correlation {np.round(corr, 3)}",
        )

    returns, falls = [], []
    for seed in seeds:
        traded, fundamental, values = simulate(crisis, config.agents, equal, seed)
        returns.append(values[-1] / values[0] - 1.0)
        falls.append(fundamental[-1] / np.array(market.initial_prices) - 1.0)
    report(
        "Equal weight loses money in a permanent crisis",
        bool(np.mean(returns) < 0.0),
        f"mean return {100 * np.mean(returns):.2f} % "
        f"(episodes {np.round(100 * np.array(returns), 1)}), "
        f"fundamentals {np.round(100 * np.mean(falls, axis=0), 1)} %",
    )

    impact = []
    for seed in seeds:
        with_buyer, _, _ = simulate(no_drift, config.agents, equal, seed)
        without, _, _ = simulate(no_drift, config.agents, cash, seed)
        impact.append((with_buyer / without - 1.0)[-200:].mean(axis=0))
    mean_impact = np.mean(impact, axis=0)
    report(
        "Buying barely moves prices without drift",
        bool(np.abs(mean_impact).max() < MAX_IMPACT),
        f"price change caused by buying {np.round(100 * mean_impact, 2)} %",
    )

    cash_returns = []
    for seed in seeds:
        _, _, values = simulate(market, config.agents, cash, seed)
        cash_returns.append(np.abs(values / values[0] - 1.0).max())
    report(
        "All cash earns exactly zero",
        bool(max(cash_returns) == 0.0),
        f"largest deviation {max(cash_returns)}",
    )
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
