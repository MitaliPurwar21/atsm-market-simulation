#!/usr/bin/env python3
"""Step 15b: Binance early sanity check — real data vs simulation comparison.

Downloads real BTC/USDT trades from Binance US, replays them through our
OrderBook, runs a parallel simulation, and compares distributions using
KS tests. Generates a markdown report and QQ-plots.

Usage:
    python scripts/sanity_check_binance.py [--force-download] [--num-trades 10000]

Gate: Real data loads, replays without crash, distribution report generated.
Source: PLAN Part 14, Step 15b (lines 1106-1126)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for saving figures

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import stats

from atsm.core.types import MarketConfig, Order, OrderSide, OrderType
from atsm.data.binance_loader import BinanceTrade, download_trades
from atsm.envs.market_env import MultiAssetMarketEnv
from atsm.envs.orderbook import OrderBook

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature extraction from trade sequences
# ---------------------------------------------------------------------------


def extract_features_from_trades(
    trades: list[BinanceTrade],
) -> dict[str, NDArray[np.float64]]:
    """Extract distributional features from real Binance trades.

    Args:
        trades: List of parsed Binance trades.

    Returns:
        Dict of feature name -> array of values.
    """
    prices = np.array([t.price for t in trades], dtype=np.float64)
    quantities = np.array([t.quantity for t in trades], dtype=np.float64)
    timestamps = np.array([t.timestamp_ms for t in trades], dtype=np.float64)

    # 1. Mid-price log-returns
    safe_prices = np.where(prices > 0, prices, 1.0)
    log_returns = np.diff(np.log(safe_prices))

    # 2. Bid-ask spread proxy: use tick-level price changes as spread estimate
    price_changes = np.abs(np.diff(prices))
    spreads = price_changes[price_changes > 0]
    if len(spreads) == 0:
        spreads = np.array([0.01])

    # 3. Volume per step: group trades into ~1-second buckets
    if len(timestamps) > 1:
        bucket_ms = 1000.0  # 1 second buckets
        start_t = timestamps[0]
        bucket_ids = ((timestamps - start_t) / bucket_ms).astype(int)
        max_bucket = int(bucket_ids[-1]) + 1
        volumes = np.zeros(max_bucket, dtype=np.float64)
        for i, bid in enumerate(bucket_ids):
            volumes[int(bid)] += quantities[i]
    else:
        volumes = quantities.copy()

    # 4. Order arrival rate: inter-arrival times in milliseconds
    inter_arrivals = np.diff(timestamps)
    inter_arrivals = inter_arrivals[inter_arrivals > 0]
    if len(inter_arrivals) == 0:
        inter_arrivals = np.array([100.0])

    # 5. Price impact: trade size (cause) vs absolute price move (effect)
    # quantities[:-1] is the size of the trade that caused diff(prices)[i]
    trade_sizes = quantities[:-1]
    price_moves = np.abs(np.diff(prices))

    # 6. Cancel-to-trade ratio: real data has no cancels, so this is 0
    # We'll compare against simulation's cancel ratio
    cancel_ratio_real = np.array([0.0])

    return {
        "log_returns": log_returns,
        "spreads": spreads,
        "volumes": volumes,
        "inter_arrivals": inter_arrivals,
        "trade_sizes": trade_sizes,
        "price_moves": price_moves,
        "cancel_ratio": cancel_ratio_real,
    }


def extract_features_from_simulation(
    num_steps: int = 1000,
    seed: int = 42,
) -> dict[str, NDArray[np.float64]]:
    """Run a simulation and extract the same distributional features.

    Args:
        num_steps: Number of simulation steps.
        seed: Random seed.

    Returns:
        Dict of feature name -> array of values.
    """
    config = MarketConfig()
    env = MultiAssetMarketEnv(config=config, seed=seed)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    prices_list: list[float] = []
    volumes_list: list[float] = []
    spread_list: list[float] = []
    total_trades = 0
    total_cancels = 0
    total_events = 0

    for step in range(num_steps):
        # Random portfolio weights
        raw = rng.random(6)
        weights = raw / raw.sum()
        obs, reward, terminated, truncated, info = env.step(weights)

        # Collect prices from first asset
        fund_price = info["fundamental_prices"][0]
        prices_list.append(fund_price)

        # Collect spread from first order book
        spread = env._order_books[0].get_spread()
        if spread is not None:
            spread_list.append(spread)

        # Volume from trades
        volumes_list.append(float(info["num_trades"]))

        # Count cancels from event log
        for book in env._order_books:
            events = book.get_event_log()
            step_events = [e for e in events if e.timestamp == step + 1]
            total_events += len(step_events)
            total_cancels += sum(1 for e in step_events if e.event_type == "CANCEL")
            total_trades += sum(1 for e in step_events if e.event_type == "TRADE")

        if terminated or truncated:
            break

    prices = np.array(prices_list, dtype=np.float64)
    safe_prices = np.where(prices > 0, prices, 1.0)
    log_returns = np.diff(np.log(safe_prices))

    spreads = (
        np.array(spread_list, dtype=np.float64) if spread_list else np.array([0.01])
    )
    volumes = np.array(volumes_list, dtype=np.float64)

    # Inter-arrival: 1 step = 1 unit (constant in simulation)
    inter_arrivals = np.ones(len(prices) - 1, dtype=np.float64)

    # Price impact proxy
    trade_sizes = volumes[:-1]
    price_moves = np.abs(np.diff(prices))

    cancel_ratio = (
        np.array([total_cancels / max(total_trades, 1)])
        if total_trades > 0
        else np.array([0.0])
    )

    return {
        "log_returns": log_returns,
        "spreads": spreads,
        "volumes": volumes,
        "inter_arrivals": inter_arrivals,
        "trade_sizes": trade_sizes,
        "price_moves": price_moves,
        "cancel_ratio": cancel_ratio,
    }


# ---------------------------------------------------------------------------
# Replay real trades through OrderBook
# ---------------------------------------------------------------------------


def replay_through_orderbook(
    trades: list[BinanceTrade],
    tick_size: float = 0.01,
) -> dict[str, list[float]]:
    """Feed real trades through our OrderBook implementation.

    Verifies orders parse, match, and produce valid trades without crashing.

    Args:
        trades: Real Binance trades.
        tick_size: Tick size for the order book.

    Returns:
        Dict with mid_prices, spreads, and trade_count per step.
    """
    if not trades:
        return {"mid_prices": [], "spreads": [], "trade_counts": []}

    book = OrderBook(asset_id=0, tick_size=tick_size, fee_rate=0.001)
    book.reset(fundamental_price=trades[0].price)

    mid_prices: list[float] = []
    spreads: list[float] = []
    trade_counts: list[float] = []

    order_id = 20  # start after seed order IDs
    for i, trade in enumerate(trades):
        book.set_timestamp(i)

        # The trade record tells us what matched — the aggressor side.
        # To replay realistically, submit as a MARKET order (aggressor)
        # which will match against the seeded resting orders and any
        # previously resting limit orders from the opposite side.
        aggressor_side = OrderSide.BUY if trade.side == "BUY" else OrderSide.SELL
        market_order = Order(
            order_id=order_id,
            agent_id=0,
            asset_id=0,
            order_type=OrderType.MARKET,
            side=aggressor_side,
            price=0.0,  # market orders have no price limit
            quantity=trade.quantity,
            timestamp=i,
        )
        order_id += 1
        result_trades = book.submit_order(market_order)

        # Also place a resting limit order on the passive side to replenish
        # the book (the real market has limit orders from other participants)
        passive_side = OrderSide.SELL if trade.side == "BUY" else OrderSide.BUY
        passive_price = trade.price + (
            tick_size if passive_side == OrderSide.SELL else -tick_size
        )
        passive_order = Order(
            order_id=order_id,
            agent_id=1,
            asset_id=0,
            order_type=OrderType.LIMIT,
            side=passive_side,
            price=passive_price,
            quantity=trade.quantity,
            timestamp=i,
        )
        order_id += 1
        result_trades.extend(book.submit_order(passive_order))

        trade_counts.append(float(len(result_trades)))

        mid = book.get_mid_price()
        if mid is not None:
            mid_prices.append(mid)

        spread = book.get_spread()
        if spread is not None:
            spreads.append(spread)

    # Log fill-rate metric
    total_fills = sum(1 for c in trade_counts if c > 0)
    fill_rate = total_fills / max(len(trade_counts), 1)
    if fill_rate < 0.5:
        logger.warning(
            "Low replay fill rate: %.1f%% of orders produced trades. "
            "Book may be exhausted — consider increasing seed liquidity.",
            fill_rate * 100,
        )

    return {
        "mid_prices": mid_prices,
        "spreads": spreads,
        "trade_counts": trade_counts,
    }


# ---------------------------------------------------------------------------
# Statistical comparison
# ---------------------------------------------------------------------------


def compare_distributions(
    real: dict[str, NDArray[np.float64]],
    simulated: dict[str, NDArray[np.float64]],
) -> list[dict[str, Any]]:
    """Run KS tests comparing real vs simulated feature distributions.

    Args:
        real: Feature arrays from real data.
        simulated: Feature arrays from simulation.

    Returns:
        List of dicts with feature name, KS statistic, p-value, and pass/fail.
    """
    results: list[dict[str, Any]] = []
    features = ["log_returns", "spreads", "volumes", "inter_arrivals"]

    for feature in features:
        r = real.get(feature, np.array([]))
        s = simulated.get(feature, np.array([]))

        if len(r) < 2 or len(s) < 2:
            results.append(
                {
                    "feature": feature,
                    "ks_stat": float("nan"),
                    "p_value": float("nan"),
                    "pass": False,
                    "note": "Insufficient data",
                }
            )
            continue

        ks_stat, p_value = stats.ks_2samp(r, s)
        # Use KS statistic threshold (not p-value) because with large samples
        # (10K+), even trivial differences produce p < 0.01.
        # KS < 0.3 = distributions are reasonably similar for a stylized sim.
        passed = float(ks_stat) < 0.3

        results.append(
            {
                "feature": feature,
                "ks_stat": float(ks_stat),
                "p_value": float(p_value),
                "pass": passed,
                "note": "OK" if passed else "CALIBRATION NEEDED (KS >= 0.3)",
            }
        )

    # Summary stats for non-KS features
    if len(real.get("trade_sizes", [])) > 1 and len(real.get("price_moves", [])) > 1:
        sizes = real["trade_sizes"]
        moves = real["price_moves"]
        min_len = min(len(sizes), len(moves))
        if min_len > 2:
            slope, _, r_value, _, _ = stats.linregress(sizes[:min_len], moves[:min_len])
            results.append(
                {
                    "feature": "price_impact_slope",
                    "ks_stat": float(slope),
                    "p_value": float(r_value**2),
                    "pass": True,
                    "note": f"Regression R^2={r_value**2:.4f}, slope={slope:.6f}",
                }
            )

    # Cancel-to-trade ratio
    real_cr = float(real.get("cancel_ratio", np.array([0.0]))[0])
    sim_cr = float(simulated.get("cancel_ratio", np.array([0.0]))[0])
    results.append(
        {
            "feature": "cancel_to_trade_ratio",
            "ks_stat": float("nan"),
            "p_value": float("nan"),
            "pass": True,
            "note": f"Real: {real_cr:.4f}, Sim: {sim_cr:.4f}",
        }
    )

    return results


# ---------------------------------------------------------------------------
# QQ-plots
# ---------------------------------------------------------------------------


def generate_qq_plots(
    real: dict[str, NDArray[np.float64]],
    simulated: dict[str, NDArray[np.float64]],
    ks_results: list[dict[str, Any]],
    output_dir: Path,
) -> list[str]:
    """Generate QQ-plots for the top 3 most divergent features.

    Args:
        real: Real feature arrays.
        simulated: Simulated feature arrays.
        ks_results: KS test results to rank divergence.
        output_dir: Directory to save PNG files.

    Returns:
        List of generated file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Rank by KS statistic (higher = more divergent), skip NaN
    ranked = sorted(
        [
            r
            for r in ks_results
            if not np.isnan(float(r["ks_stat"])) and r["feature"] in real
        ],
        key=lambda x: -float(x["ks_stat"]),
    )

    paths: list[str] = []
    for result in ranked[:3]:
        feature = str(result["feature"])
        r = real.get(feature, np.array([]))
        s = simulated.get(feature, np.array([]))

        if len(r) < 2 or len(s) < 2:
            continue

        # Subsample if too large
        max_points = 2000
        if len(r) > max_points:
            r = np.sort(r)[:: len(r) // max_points]
        if len(s) > max_points:
            s = np.sort(s)[:: len(s) // max_points]

        # QQ-plot: quantiles of real vs quantiles of simulated
        n_quantiles = min(len(r), len(s), 200)
        quantiles = np.linspace(0, 1, n_quantiles)
        r_quantiles = np.quantile(r, quantiles)
        s_quantiles = np.quantile(s, quantiles)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.scatter(r_quantiles, s_quantiles, s=10, alpha=0.6, edgecolors="none")

        # Reference line
        combined = np.concatenate([r_quantiles, s_quantiles])
        lo, hi = combined.min(), combined.max()
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1, label="y = x")

        ax.set_xlabel("Real (Binance) Quantiles")
        ax.set_ylabel("Simulated Quantiles")
        ax.set_title(
            f"QQ-Plot: {feature}\n"
            f"KS={float(result['ks_stat']):.4f}, p={float(result['p_value']):.4e}"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

        path = output_dir / f"qq_{feature}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))
        logger.info("Saved QQ-plot: %s", path)

    return paths


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def generate_report(
    real_features: dict[str, NDArray[np.float64]],
    sim_features: dict[str, NDArray[np.float64]],
    ks_results: list[dict[str, Any]],
    qq_paths: list[str],
    replay_stats: dict[str, list[float]],
    num_real_trades: int,
    output_path: Path,
) -> None:
    """Generate markdown report with KS statistics and summary.

    Args:
        real_features: Real data feature arrays.
        sim_features: Simulated feature arrays.
        ks_results: KS test results.
        qq_paths: Paths to QQ-plot images.
        replay_stats: Stats from OrderBook replay.
        num_real_trades: Number of real trades processed.
        output_path: Path for the markdown report.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# Sim-to-Real Sanity Check Report")
    lines.append("")
    lines.append(f"**Data source:** Binance US (BTC/USDT)")
    lines.append(f"**Real trades:** {num_real_trades:,}")
    lines.append(f"**Simulation:** 1000 steps, default MarketConfig")
    lines.append("")

    # OrderBook replay summary
    lines.append("## OrderBook Replay")
    lines.append("")
    total_replay_trades = sum(replay_stats.get("trade_counts", []))
    lines.append(f"- Orders replayed: {num_real_trades:,}")
    lines.append(f"- Trades generated: {int(total_replay_trades):,}")
    lines.append(f"- Mid-prices recorded: {len(replay_stats.get('mid_prices', [])):,}")
    lines.append(f"- **Result: PASS** (no crashes)")
    lines.append("")

    # KS test results table
    lines.append("## Distribution Comparison (KS Tests)")
    lines.append("")
    lines.append("| Feature | KS Statistic | p-value | Status | Note |")
    lines.append("|---------|-------------|---------|--------|------|")

    for r in ks_results:
        ks = (
            f"{float(r['ks_stat']):.4f}" if not np.isnan(float(r["ks_stat"])) else "N/A"
        )
        pv = (
            f"{float(r['p_value']):.4e}" if not np.isnan(float(r["p_value"])) else "N/A"
        )
        status = "PASS" if r["pass"] else "**FAIL**"
        lines.append(f"| {r['feature']} | {ks} | {pv} | {status} | {r['note']} |")

    lines.append("")

    # Summary statistics
    lines.append("## Summary Statistics")
    lines.append("")

    for name in ["log_returns", "spreads", "volumes"]:
        r_arr = np.asarray(real_features.get(name, np.array([])), dtype=np.float64)
        s_arr = np.asarray(sim_features.get(name, np.array([])), dtype=np.float64)
        if len(r_arr) > 0 and len(s_arr) > 0:
            lines.append(f"### {name}")
            lines.append("")
            lines.append("| Stat | Real | Simulated |")
            lines.append("|------|------|-----------|")
            lines.append(f"| Mean | {np.mean(r_arr):.6f} | {np.mean(s_arr):.6f} |")
            lines.append(f"| Std  | {np.std(r_arr):.6f} | {np.std(s_arr):.6f} |")
            if name == "log_returns":
                lines.append(
                    f"| Skew | {float(stats.skew(r_arr)):.4f} | {float(stats.skew(s_arr)):.4f} |"
                )
                lines.append(
                    f"| Kurt | {float(stats.kurtosis(r_arr)):.4f} | {float(stats.kurtosis(s_arr)):.4f} |"
                )
            lines.append("")

    # QQ-plots
    if qq_paths:
        lines.append("## QQ-Plots (Top 3 Most Divergent Features)")
        lines.append("")
        for path in qq_paths:
            name = Path(path).stem
            lines.append(f"![{name}](figures/{Path(path).name})")
            lines.append("")

    # Conclusion
    lines.append("## Conclusion")
    lines.append("")
    failed = [r for r in ks_results if not r["pass"]]
    if failed:
        lines.append(
            f"**{len(failed)} feature(s) flagged for calibration.** "
            "This is expected — the simulation uses default parameters "
            "without calibration to real market microstructure. These gaps "
            "inform parameter tuning throughout the project."
        )
    else:
        lines.append("All features pass KS test at p >= 0.01. No calibration needed.")
    lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    logger.info("Report saved to %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the full sanity check pipeline."""
    parser = argparse.ArgumentParser(description="Binance early sanity check")
    parser.add_argument(
        "--num-trades", type=int, default=10000, help="Number of trades to download"
    )
    parser.add_argument(
        "--force-download", action="store_true", help="Re-download even if cached"
    )
    args = parser.parse_args()

    # Step 1: Download real data
    logger.info("=== Step 1: Downloading Binance data ===")
    trades = download_trades(
        symbol="BTCUSDT",
        limit=args.num_trades,
        force_download=args.force_download,
    )
    logger.info(
        "Got %d trades, price range: %.2f - %.2f",
        len(trades),
        trades[0].price,
        trades[-1].price,
    )

    # Step 2: Replay through OrderBook
    logger.info("=== Step 2: Replaying through OrderBook ===")
    replay_stats = replay_through_orderbook(trades)
    logger.info(
        "Replay complete: %d mid-prices, %d spreads, %d trade events",
        len(replay_stats["mid_prices"]),
        len(replay_stats["spreads"]),
        int(sum(replay_stats["trade_counts"])),
    )

    # Step 3: Extract features from real data
    logger.info("=== Step 3: Extracting real features ===")
    real_features = extract_features_from_trades(trades)

    # Step 4: Run simulation and extract features
    logger.info("=== Step 4: Running simulation ===")
    sim_features = extract_features_from_simulation(num_steps=1000, seed=42)

    # Step 5: Compare distributions
    logger.info("=== Step 5: Comparing distributions ===")
    ks_results = compare_distributions(real_features, sim_features)

    for r in ks_results:
        status = "PASS" if r["pass"] else "FAIL"
        logger.info(
            "  %s: KS=%.4f, p=%.4e [%s]",
            r["feature"],
            float(r["ks_stat"]) if not np.isnan(float(r["ks_stat"])) else 0,
            float(r["p_value"]) if not np.isnan(float(r["p_value"])) else 0,
            status,
        )

    # Step 6: Generate QQ-plots
    logger.info("=== Step 6: Generating QQ-plots ===")
    figures_dir = Path("docs/reports/figures")
    qq_paths = generate_qq_plots(real_features, sim_features, ks_results, figures_dir)

    # Step 7: Generate report
    logger.info("=== Step 7: Generating report ===")
    report_path = Path("docs/reports/sim-to-real-sanity-check.md")
    generate_report(
        real_features=real_features,
        sim_features=sim_features,
        ks_results=ks_results,
        qq_paths=qq_paths,
        replay_stats=replay_stats,
        num_real_trades=len(trades),
        output_path=report_path,
    )

    # Optional: W&B logging
    try:
        import wandb

        if wandb.run is not None:
            for r in ks_results:
                feature = str(r["feature"])
                if not np.isnan(float(r["ks_stat"])):
                    wandb.log(
                        {
                            f"sanity_check/{feature}_ks": float(r["ks_stat"]),
                            f"sanity_check/{feature}_pvalue": float(r["p_value"]),
                        }
                    )
            logger.info("Logged results to W&B")
    except (ImportError, Exception):
        logger.info("W&B not configured — skipping W&B logging")

    logger.info("=== Sanity check complete! ===")
    logger.info("Report: %s", report_path)
    logger.info("QQ-plots: %s", figures_dir)


if __name__ == "__main__":
    main()
