"""Binance historical trade data loader with local caching.

Downloads trade data from the Binance US public API and caches it locally
for reproducibility. No authentication required.

Source: PLAN Part 11, lines 881-883; Part 14, Step 15b
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

# Binance US public API (no geo-restrictions like main Binance)
_BINANCE_US_BASE_URL = "https://api.binance.us/api/v3"
_DEFAULT_CACHE_DIR = Path("data/raw")


@dataclass
class BinanceTrade:
    """A single parsed Binance trade.

    Attributes:
        trade_id: Binance trade ID.
        price: Trade execution price.
        quantity: Trade size.
        timestamp_ms: Unix timestamp in milliseconds.
        is_buyer_maker: True if the buyer was the maker (seller was aggressor).
    """

    trade_id: int
    price: float
    quantity: float
    timestamp_ms: int
    is_buyer_maker: bool

    @property
    def side(self) -> str:
        """Aggressor side: 'SELL' if buyer was maker, else 'BUY'."""
        return "SELL" if self.is_buyer_maker else "BUY"


def download_trades(
    symbol: str = "BTCUSDT",
    limit: int = 1000,
    cache_dir: Path = _DEFAULT_CACHE_DIR,
    force_download: bool = False,
) -> list[BinanceTrade]:
    """Download historical trades from Binance US and cache locally.

    Downloads up to `limit` recent trades. If cached file exists and
    force_download is False, loads from cache instead.

    Args:
        symbol: Trading pair (e.g., "BTCUSDT").
        limit: Number of trades to download (max 1000 per API call).
        cache_dir: Directory for the cache file.
        force_download: If True, re-download even if cache exists.

    Returns:
        List of parsed BinanceTrade objects.

    Raises:
        requests.HTTPError: If the API request fails.
    """
    cache_path = cache_dir / f"binance_{symbol.lower()}_trades.json"

    if cache_path.exists() and not force_download:
        logger.info("Loading cached trades from %s", cache_path)
        return _load_from_cache(cache_path)

    logger.info("Downloading %d trades for %s from Binance US", limit, symbol)
    all_batches: list[list[dict[str, Any]]] = []
    remaining = limit

    # Use aggTrades endpoint, paginate backwards using endTime
    # (most recent trades first, then progressively older)
    end_time: int | None = None
    while remaining > 0:
        batch_size = min(remaining, 1000)
        params: dict[str, Any] = {"symbol": symbol, "limit": batch_size}
        if end_time is not None:
            params["endTime"] = end_time

        resp = requests.get(
            f"{_BINANCE_US_BASE_URL}/aggTrades",
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()

        if not batch:
            break

        # Convert aggTrades format to match trades format
        converted: list[dict[str, Any]] = []
        for t in batch:
            converted.append(
                {
                    "id": t["a"],
                    "price": t["p"],
                    "qty": t["q"],
                    "time": t["T"],
                    "isBuyerMaker": t["m"],
                    "isBestMatch": True,
                }
            )

        all_batches.append(converted)
        remaining -= len(batch)
        # Next batch: get trades before the earliest in this batch
        end_time = batch[0]["T"] - 1

        logger.info(
            "Downloaded %d/%d trades",
            limit - remaining,
            limit,
        )

    # Reverse batches so trades are in chronological order
    all_trades_raw: list[dict[str, Any]] = []
    for batch in reversed(all_batches):
        all_trades_raw.extend(batch)

    # Deduplicate on trade ID to handle timestamp boundary overlaps
    seen_ids: set[int] = set()
    all_trades: list[dict[str, Any]] = []
    for t in all_trades_raw:
        tid = t["id"]
        if tid not in seen_ids:
            seen_ids.add(tid)
            all_trades.append(t)

    if len(all_trades_raw) != len(all_trades):
        logger.warning(
            "Removed %d duplicate trades during deduplication",
            len(all_trades_raw) - len(all_trades),
        )

    if len(all_trades) < limit:
        logger.warning(
            "Downloaded %d trades, requested %d — data may be incomplete",
            len(all_trades),
            limit,
        )

    # Parse BEFORE caching to catch schema errors early
    parsed = _parse_trades(all_trades)

    # Cache validated data to disk
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(all_trades, f)
    logger.info("Cached %d trades to %s", len(all_trades), cache_path)

    return parsed


def _load_from_cache(cache_path: Path) -> list[BinanceTrade]:
    """Load and parse trades from a cached JSON file.

    Args:
        cache_path: Path to the cached JSON file.

    Returns:
        List of parsed BinanceTrade objects.
    """
    with open(cache_path) as f:
        raw = json.load(f)
    logger.info("Loaded %d trades from cache", len(raw))
    try:
        return _parse_trades(raw)
    except KeyError as e:
        raise ValueError(
            f"Cache file {cache_path} has incompatible schema (missing key: {e}). "
            f"Delete the file and re-run with --force-download."
        ) from e


def _parse_trades(raw_trades: list[dict[str, Any]]) -> list[BinanceTrade]:
    """Parse raw Binance API response into BinanceTrade objects.

    Args:
        raw_trades: List of dicts from the Binance API.

    Returns:
        List of BinanceTrade objects sorted by timestamp.
    """
    trades = []
    for t in raw_trades:
        trades.append(
            BinanceTrade(
                trade_id=t["id"],
                price=float(t["price"]),
                quantity=float(t["qty"]),
                timestamp_ms=t["time"],
                is_buyer_maker=t["isBuyerMaker"],
            )
        )
    trades.sort(key=lambda x: x.timestamp_ms)
    return trades
