"""Data loaders: LOBSTER, synthetic calibrated, and polars-based pipeline.

All loaders return polars DataFrames for consistent downstream processing.
Supports:
    - LOBSTER L3 order book data (NASDAQ millisecond-level)
    - Calibrated synthetic data generation (GBM with realistic parameters)
    - Binance trade data conversion to polars

Source: PLAN Part 11, lines 881-900; Part 14, Step 35
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LOBSTER L3 Order Book Data
# ---------------------------------------------------------------------------


def load_lobster_orderbook(
    message_file: Path,
    orderbook_file: Path,
    num_levels: int = 5,
) -> pl.DataFrame:
    """Load LOBSTER L3 order book data into a polars DataFrame.

    LOBSTER provides two files per day:
        - message file: event type, timestamp, order details
        - orderbook file: L2 snapshot after each event

    Args:
        message_file: Path to LOBSTER message CSV (no header).
            Columns: timestamp, event_type, order_id, size, price, direction.
        orderbook_file: Path to LOBSTER orderbook CSV (no header).
            Columns: ask_price_1, ask_size_1, bid_price_1, bid_size_1, ...
        num_levels: Number of price levels to load (default 5).

    Returns:
        polars DataFrame with columns: timestamp, event_type, order_id,
        size, price, direction, plus ask/bid price/size columns per level.

    Raises:
        FileNotFoundError: If either file does not exist.
    """
    if not message_file.exists():
        raise FileNotFoundError(f"LOBSTER message file not found: {message_file}")
    if not orderbook_file.exists():
        raise FileNotFoundError(f"LOBSTER orderbook file not found: {orderbook_file}")

    # Message file: 6 columns, no header
    msg_cols = ["timestamp", "event_type", "order_id", "size", "price", "direction"]
    messages = pl.read_csv(
        message_file,
        has_header=False,
        new_columns=msg_cols,
    )

    # Orderbook file: 4 * num_levels columns, no header
    ob_cols: list[str] = []
    for i in range(1, num_levels + 1):
        ob_cols.extend([
            f"ask_price_{i}", f"ask_size_{i}",
            f"bid_price_{i}", f"bid_size_{i}",
        ])

    orderbook = pl.read_csv(
        orderbook_file,
        has_header=False,
        new_columns=ob_cols,
        n_threads=4,
    )

    # LOBSTER prices are in 10000ths of a dollar
    price_cols = [c for c in ob_cols if "price" in c]
    orderbook = orderbook.with_columns(
        [pl.col(c).cast(pl.Float64) / 10000.0 for c in price_cols]
    )
    messages = messages.with_columns(
        pl.col("price").cast(pl.Float64) / 10000.0
    )

    # Combine: each row is one event + the resulting orderbook snapshot
    if messages.height != orderbook.height:
        logger.warning(
            "Message/orderbook row count mismatch: %d vs %d. Truncating to min.",
            messages.height, orderbook.height,
        )
        n = min(messages.height, orderbook.height)
        messages = messages.head(n)
        orderbook = orderbook.head(n)

    result = pl.concat([messages, orderbook], how="horizontal")
    logger.info(
        "Loaded LOBSTER data: %d events, %d levels from %s",
        result.height, num_levels, message_file.name,
    )
    return result


def lobster_to_price_series(
    lobster_df: pl.DataFrame,
    resample_ms: int = 1000,
) -> pl.DataFrame:
    """Convert LOBSTER event data to a resampled mid-price time series.

    Args:
        lobster_df: DataFrame from load_lobster_orderbook.
        resample_ms: Resampling interval in milliseconds.

    Returns:
        polars DataFrame with columns: timestamp_ms, mid_price, spread,
        ask_price, bid_price, volume.
    """
    df = lobster_df.with_columns(
        ((pl.col("ask_price_1") + pl.col("bid_price_1")) / 2.0).alias("mid_price"),
        (pl.col("ask_price_1") - pl.col("bid_price_1")).alias("spread"),
    )

    # Convert timestamp to milliseconds (LOBSTER uses seconds with decimals)
    df = df.with_columns(
        (pl.col("timestamp") * 1000).cast(pl.Int64).alias("timestamp_ms"),
    )

    # Resample: group by time bucket, take last mid_price per bucket
    df = df.with_columns(
        (pl.col("timestamp_ms") // resample_ms * resample_ms).alias("time_bucket"),
    )

    resampled = (
        df.sort("timestamp_ms")
        .group_by("time_bucket")
        .agg(
            pl.col("mid_price").last().alias("mid_price"),
            pl.col("spread").mean().alias("spread"),
            pl.col("ask_price_1").last().alias("ask_price"),
            pl.col("bid_price_1").last().alias("bid_price"),
            pl.col("size").sum().alias("volume"),
        )
        .sort("time_bucket")
        .rename({"time_bucket": "timestamp_ms"})
    )

    logger.info(
        "Resampled to %d bars at %dms resolution",
        resampled.height, resample_ms,
    )
    return resampled


# ---------------------------------------------------------------------------
# Calibrated Synthetic Data
# ---------------------------------------------------------------------------


def generate_synthetic_prices(
    num_assets: int = 5,
    num_steps: int = 1000,
    initial_prices: list[float] | None = None,
    drifts: list[float] | None = None,
    volatilities: list[float] | None = None,
    correlation_matrix: NDArray[np.float64] | None = None,
    seed: int = 42,
) -> pl.DataFrame:
    """Generate calibrated synthetic price data via correlated GBM.

    Produces realistic price series for testing without real data.

    Args:
        num_assets: Number of assets.
        num_steps: Number of timesteps.
        initial_prices: Starting prices per asset. Defaults to [100.0] * n.
        drifts: Per-step drift per asset. Defaults to [0.0001] * n.
        volatilities: Per-step volatility per asset. Defaults to [0.002] * n.
        correlation_matrix: Asset correlation matrix. Defaults to identity.
        seed: Random seed.

    Returns:
        polars DataFrame with columns: step, asset_0, asset_1, ..., asset_n-1.
    """
    rng = np.random.default_rng(seed)

    if initial_prices is None:
        initial_prices = [100.0] * num_assets
    if drifts is None:
        drifts = [0.0001] * num_assets
    if volatilities is None:
        volatilities = [0.002] * num_assets
    if correlation_matrix is None:
        correlation_matrix = np.eye(num_assets, dtype=np.float64)

    mu = np.array(drifts)
    sigma = np.array(volatilities)

    # Cholesky decomposition for correlated normals
    L = np.linalg.cholesky(correlation_matrix)

    prices = np.zeros((num_steps + 1, num_assets), dtype=np.float64)
    prices[0] = initial_prices

    for t in range(num_steps):
        z = rng.standard_normal(num_assets)
        correlated_z = L @ z
        prices[t + 1] = prices[t] * np.exp(
            (mu - 0.5 * sigma**2) + sigma * correlated_z
        )

    # Build polars DataFrame
    data: dict[str, Any] = {"step": list(range(num_steps + 1))}
    for i in range(num_assets):
        data[f"asset_{i}"] = prices[:, i].tolist()

    df = pl.DataFrame(data)
    logger.info("Generated %d-step synthetic prices for %d assets", num_steps, num_assets)
    return df


def compute_returns(prices_df: pl.DataFrame) -> pl.DataFrame:
    """Compute per-step returns from a price DataFrame.

    Args:
        prices_df: DataFrame with step column and asset_* columns.

    Returns:
        DataFrame with step and return_* columns (one fewer row).
    """
    asset_cols = [c for c in prices_df.columns if c.startswith("asset_")]
    return_exprs = [
        (pl.col(c) / pl.col(c).shift(1) - 1.0).alias(c.replace("asset_", "return_"))
        for c in asset_cols
    ]

    return (
        prices_df.with_columns(return_exprs)
        .drop(asset_cols)
        .slice(1)  # drop first row (NaN returns)
    )


# ---------------------------------------------------------------------------
# Binance to polars conversion
# ---------------------------------------------------------------------------


def binance_trades_to_polars(
    symbol: str = "BTCUSDT",
    limit: int = 1000,
    force_download: bool = False,
) -> pl.DataFrame:
    """Download Binance trades and return as polars DataFrame.

    Wraps the existing binance_loader module with polars output.

    Args:
        symbol: Trading pair.
        limit: Number of trades.
        force_download: Force re-download.

    Returns:
        polars DataFrame with columns: trade_id, price, quantity,
        timestamp_ms, side.
    """
    from atsm.data.binance_loader import download_trades

    trades = download_trades(symbol=symbol, limit=limit, force_download=force_download)

    data = {
        "trade_id": [t.trade_id for t in trades],
        "price": [t.price for t in trades],
        "quantity": [t.quantity for t in trades],
        "timestamp_ms": [t.timestamp_ms for t in trades],
        "side": [t.side for t in trades],
    }
    return pl.DataFrame(data)
