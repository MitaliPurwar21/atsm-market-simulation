#!/usr/bin/env python3
"""How much does the best of N backtests overstate a strategy's skill?

Every strategy trades on simulated prices, so its true Sharpe ratio is known.
Part 1 selects the best of N strategies without any skill. Part 2 hides one
skilled strategy among them and checks how often it is found.

Usage:
    python prototypes/backtest_overfitting/prototype.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from atsm.configs.loader import load_config
from atsm.envs.price_process import FundamentalPriceProcess
from atsm.training.direct import with_random_start

FOLDER = Path(__file__).parent
STEPS = 1000  # length of a backtest, about four years of daily data
BLOCK = 20  # a strategy changes its position every 20 steps
COUNTS = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
REPLICATIONS = 500
SKILL = [0.6, 1.0]  # share of blocks in which the skilled strategy knows the regime
YEAR = np.sqrt(252)


def simulate(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Asset returns (steps, assets) and whether each step is in a bull market."""
    market = with_random_start(load_config("configs/mac.yaml").market, seed)
    process = FundamentalPriceProcess(market, np.random.default_rng(seed))
    prices, bull = [np.array(market.initial_prices)], []
    for _ in range(STEPS):
        bull.append(int(process._regime.current_regime) == 0)
        prices.append(process.step().copy())
    prices = np.array(prices)
    return prices[1:] / prices[:-1] - 1.0, np.array(bull)


def random_positions(rng: np.random.Generator, count: int, assets: int) -> np.ndarray:
    """Long or short at random: the expected return is zero in every market."""
    return rng.choice([-1.0, 1.0], size=(count, STEPS // BLOCK, assets))


def skilled_positions(
    rng: np.random.Generator, bull: np.ndarray, assets: int, share: float
) -> np.ndarray:
    """Long in bull and short in other regimes in some blocks, random otherwise."""
    direction = np.where(bull[::BLOCK], 1.0, -1.0)[:, None].repeat(assets, axis=1)
    chosen = rng.random(STEPS // BLOCK) < share
    noise = random_positions(rng, 1, assets)[0]
    return np.where(chosen[:, None], direction, noise)[None]


def profits(positions: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Return of each strategy at each step, equal capital per asset."""
    blocks = returns.reshape(STEPS // BLOCK, BLOCK, -1)
    pnl = np.einsum("nba,bta->nbt", positions, blocks) / returns.shape[1]
    return pnl.reshape(len(positions), STEPS)


def sharpe(pnl: np.ndarray) -> np.ndarray:
    """Sharpe ratio per step."""
    return pnl.mean(axis=1) / pnl.std(axis=1, ddof=1)


def probability_of_skill(pnl: np.ndarray, hurdle: float) -> float:
    """Probabilistic Sharpe ratio: P(true Sharpe ratio > hurdle)."""
    value = sharpe(pnl[None])[0]
    skew, kurtosis = stats.skew(pnl), stats.kurtosis(pnl, fisher=False)
    error = np.sqrt((1 - skew * value + (kurtosis - 1) / 4 * value**2) / (STEPS - 1))
    return float(stats.norm.cdf((value - hurdle) / error))


def expected_maximum(sharpes: np.ndarray) -> float:
    """Expected best Sharpe ratio of N strategies without skill.

    Hurdle of the deflated Sharpe ratio (Bailey and Lopez de Prado, 2014).
    """
    count = len(sharpes)
    if count == 1:
        return 0.0
    upper = stats.norm.ppf(1 - 1 / count)
    lower = stats.norm.ppf(1 - 1 / (count * np.e))
    spread = sharpes.std(ddof=1)
    return float(spread * ((1 - np.euler_gamma) * upper + np.euler_gamma * lower))


def main() -> None:
    """Run both parts, then write the table and the figure."""
    records = []
    true_sharpe = {share: [] for share in SKILL}
    for replication in range(REPLICATIONS):
        rng = np.random.default_rng((replication, 7))
        returns, bull = simulate(7_000_000 + 2 * replication)
        fresh, fresh_bull = simulate(7_000_001 + 2 * replication)
        assets = returns.shape[1]
        positions = random_positions(rng, max(COUNTS), assets)
        pnl = profits(positions, returns)
        values = sharpe(pnl)

        for count in COUNTS:
            best = int(values[:count].argmax())
            hurdle = expected_maximum(values[:count])
            later = sharpe(profits(positions[best : best + 1], fresh))[0]
            records.append(
                {
                    "part": "no skill",
                    "skill": 0.0,
                    "strategies": count,
                    "replication": replication,
                    "backtest": values[best] * YEAR,
                    "fresh_data": later * YEAR,
                    "hurdle": hurdle * YEAR,
                    "plain_accepts": probability_of_skill(pnl[best], 0.0) > 0.95,
                    "deflated_accepts": probability_of_skill(pnl[best], hurdle) > 0.95,
                    "skilled_selected": False,
                }
            )

        for share in SKILL:
            skilled = profits(skilled_positions(rng, bull, assets, share), returns)
            true_sharpe[share].append(
                profits(skilled_positions(rng, fresh_bull, assets, share), fresh)[0]
            )
            for count in COUNTS:
                pool = np.append(values[: count - 1], sharpe(skilled))
                best = int(pool.argmax())
                found = best == count - 1
                series = skilled[0] if found else pnl[best]
                hurdle = expected_maximum(pool)
                records.append(
                    {
                        "part": "one skilled",
                        "skill": share,
                        "strategies": count,
                        "replication": replication,
                        "backtest": pool[best] * YEAR,
                        "fresh_data": float("nan"),
                        "hurdle": hurdle * YEAR,
                        "plain_accepts": probability_of_skill(series, 0.0) > 0.95,
                        "deflated_accepts": probability_of_skill(series, hurdle) > 0.95,
                        "skilled_selected": found,
                    }
                )

    def average(part: str, skill: float, key: str) -> np.ndarray:
        return np.array(
            [
                np.mean(
                    [
                        r[key]
                        for r in records
                        if r["part"] == part
                        and r["skill"] == skill
                        and r["strategies"] == n
                    ]
                )
                for n in COUNTS
            ]
        )

    truth = {
        s: sharpe(np.concatenate(v)[None])[0] * YEAR for s, v in true_sharpe.items()
    }
    table = {
        "backtest": average("no skill", 0.0, "backtest"),
        "fresh data": average("no skill", 0.0, "fresh_data"),
        "hurdle": average("no skill", 0.0, "hurdle"),
        "plain test accepts": average("no skill", 0.0, "plain_accepts"),
        "deflated test accepts": average("no skill", 0.0, "deflated_accepts"),
    }
    for share in SKILL:
        found = [
            np.mean(
                [
                    r["skilled_selected"] and r["deflated_accepts"]
                    for r in records
                    if r["skill"] == share and r["strategies"] == n
                ]
            )
            for n in COUNTS
        ]
        table[f"selected, true SR {truth[share]:.2f}"] = average(
            "one skilled", share, "skilled_selected"
        )
        table[f"confirmed, true SR {truth[share]:.2f}"] = np.array(found)
    print(f"{'strategies':28}" + "".join(f"{n:>8}" for n in COUNTS))
    for name, row in table.items():
        print(f"{name:28}" + "".join(f"{v:8.2f}" for v in row))
    with open(FOLDER / "results.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["measure", *COUNTS])
        writer.writerows([name, *row.round(4)] for name, row in table.items())
    gap = table["backtest"] - table["fresh data"]
    logs = np.log(COUNTS)
    for name, x in (("log N", logs), ("sqrt(log N)", np.sqrt(logs))):
        fit = stats.linregress(x, gap)
        print(f"gap against {name}: R^2 = {fit.rvalue**2:.4f}")

    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 9}
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.3))
    left.plot(COUNTS, table["backtest"], color="#2a78d6", lw=2, marker="o", ms=4)
    left.plot(COUNTS, table["fresh data"], color="#1baf7a", lw=2, marker="o", ms=4)
    left.plot(COUNTS, table["hurdle"], color="#52514e", lw=1.2, ls="--")
    left.text(3000, 1.45, "best backtest", ha="center", color="#2a78d6")
    left.text(300, 0.12, "same strategy, new data", ha="center", color="#12805a")
    left.text(60, 1.55, "expected from luck", ha="right", color="#52514e")
    left.set_title("N strategies without skill", loc="left", fontsize=10)
    left.set_ylabel("Annualized Sharpe ratio")
    for share, color in zip(SKILL, ("#eda100", "#2a78d6"), strict=True):
        name = f"true Sharpe ratio {truth[share]:.2f}"
        right.plot(
            COUNTS,
            100 * table[f"confirmed, true SR {truth[share]:.2f}"],
            color=color,
            lw=2,
            marker="o",
            ms=4,
            label=name,
        )
    right.set_title("One skilled strategy among N", loc="left", fontsize=10)
    right.set_ylabel("Found and confirmed (%)")
    right.set_ylim(0, 100)
    right.legend(frameon=False)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("Number of strategies tried, N")
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FOLDER / "figure.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
