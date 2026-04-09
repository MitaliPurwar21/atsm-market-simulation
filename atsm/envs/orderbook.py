"""Continuous double auction order book with price-time priority matching.

Implements a price-level aggregated order book with:
- SortedDict for bids (descending) and asks (ascending)
- FIFO deque per price level for time priority
- O(1) cancel via order_index
- LIMIT, MARKET, IOC, and CANCEL order types
- Configurable transaction fees
- Tick-size rounding on all incoming prices
- L3 event logging for every submission, cancellation, and trade
- Order book seeding on reset for initial liquidity

Source: PLAN Part 3, lines 148-173
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from sortedcontainers import SortedDict

from atsm.core.constants import (
    ORDERBOOK_SEED_LEVELS,
    ORDERBOOK_SEED_QUANTITY,
    SYSTEM_AGENT_ID,
)
from atsm.core.types import (
    AgentID,
    AssetID,
    Order,
    OrderID,
    OrderSide,
    OrderType,
    Timestamp,
    Trade,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# L3 Event Log
# ---------------------------------------------------------------------------


@dataclass
class OrderEvent:
    """A single L3 event log entry.

    Attributes:
        timestamp: Step number when the event occurred.
        event_type: One of "SUBMIT", "CANCEL", "TRADE", "EXPIRE".
        order_id: Order involved.
        agent_id: Agent that owns the order.
        side: BUY or SELL.
        price: Price of the order or trade.
        quantity: Quantity involved.
        details: Optional extra info (e.g., trade counterparty).
    """

    timestamp: Timestamp
    event_type: str
    order_id: OrderID
    agent_id: AgentID
    side: OrderSide
    price: float
    quantity: float
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Order Book
# ---------------------------------------------------------------------------


class OrderBook:
    """Price-level aggregated order book for a single asset.

    Bids are stored in descending price order, asks in ascending price order.
    Each price level holds a FIFO deque of orders for time priority matching.

    Attributes:
        asset_id: Which asset this order book is for.
        tick_size: Minimum price increment.
        fee_rate: Proportional transaction fee per trade.
    """

    def __init__(
        self,
        asset_id: AssetID,
        tick_size: float = 0.01,
        fee_rate: float = 0.001,
    ) -> None:
        """Initialize the order book.

        Args:
            asset_id: Index of the asset this book manages.
            tick_size: Minimum price increment for rounding.
            fee_rate: Proportional fee charged on each trade's value.
        """
        self.asset_id = asset_id
        self.tick_size = tick_size
        self.fee_rate = fee_rate

        # Bids: descending by price (negate keys for SortedDict)
        # Keys are -price so SortedDict iteration gives highest price first
        self._bids: SortedDict[float, deque[Order]] = SortedDict()
        # Asks: ascending by price (natural SortedDict order)
        self._asks: SortedDict[float, deque[Order]] = SortedDict()
        # O(1) lookup for cancellation
        self._order_index: dict[OrderID, Order] = {}
        # Track which side each order is on for cancel
        self._order_side: dict[OrderID, OrderSide] = {}

        # L3 event log
        self._event_log: list[OrderEvent] = []

        # Auto-incrementing IDs
        self._next_order_id: int = 0
        self._next_trade_id: int = 0

        # Current timestamp (set externally per step)
        self._timestamp: Timestamp = 0

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def submit_order(self, order: Order) -> list[Trade]:
        """Submit an order to the book.

        Handles LIMIT, MARKET, IOC, and CANCEL order types. Prices are
        rounded to tick_size before processing.

        Args:
            order: The order to submit.

        Returns:
            List of trades generated (may be empty).
        """
        if order.order_type == OrderType.CANCEL:
            self._process_cancel(order)
            return []

        # Round price to tick size
        order = Order(
            order_id=order.order_id,
            agent_id=order.agent_id,
            asset_id=order.asset_id,
            order_type=order.order_type,
            side=order.side,
            price=self._round_to_tick(order.price),
            quantity=order.quantity,
            timestamp=order.timestamp,
        )

        # Log submission
        self._log_event("SUBMIT", order)

        if order.order_type == OrderType.MARKET:
            return self._process_market_order(order)
        elif order.order_type == OrderType.LIMIT:
            return self._process_limit_order(order)
        elif order.order_type == OrderType.IOC:
            return self._process_ioc_order(order)
        else:
            logger.warning("Unknown order type: %s", order.order_type)
            return []

    def cancel_order(self, order_id: OrderID) -> bool:
        """Cancel an order by its ID.

        Args:
            order_id: The ID of the order to cancel.

        Returns:
            True if the order was found and cancelled, False otherwise.
        """
        if order_id not in self._order_index:
            return False

        # Invariant: _order_index and _order_side must always be in sync.
        # If they diverge, a caller submitted an order ID that collided
        # with the book's internal namespace — purge from all structures.
        if order_id not in self._order_side:
            phantom = self._order_index.pop(order_id)
            # Remove ghost order from price-level deques (side unknown)
            for book_side in (self._bids, self._asks):
                for key in list(book_side.keys()):
                    if key in book_side:
                        book_side[key] = deque(
                            o for o in book_side[key] if o.order_id != order_id
                        )
                        if not book_side[key]:
                            del book_side[key]
            logger.error(
                "Order ID namespace collision: order_id=%d, agent=%d. "
                "Check agent ID offset configuration.",
                order_id, phantom.agent_id,
            )
            return False

        order = self._order_index[order_id]
        side = self._order_side[order_id]

        # Remove from the appropriate book
        if side == OrderSide.BUY:
            key = -order.price
            book = self._bids
        else:
            key = order.price
            book = self._asks

        if key in book:
            level = book[key]
            # Find and remove the order from the deque
            new_level = deque(o for o in level if o.order_id != order_id)
            if len(new_level) == 0:
                del book[key]
            else:
                book[key] = new_level

        # Clean up index
        del self._order_index[order_id]
        del self._order_side[order_id]

        self._log_event("CANCEL", order)
        return True

    def get_best_bid(self) -> float | None:
        """Return the best (highest) bid price, or None if no bids.

        Returns:
            Best bid price or None.
        """
        if not self._bids:
            return None
        # Keys are negated, so first key is most negative = highest price
        return float(-self._bids.keys()[0])

    def get_best_ask(self) -> float | None:
        """Return the best (lowest) ask price, or None if no asks.

        Returns:
            Best ask price or None.
        """
        if not self._asks:
            return None
        return float(self._asks.keys()[0])

    def get_mid_price(self) -> float | None:
        """Return the mid price (average of best bid and ask).

        Returns:
            Mid price or None if either side is empty.
        """
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid is None or best_ask is None:
            return None
        return (best_bid + best_ask) / 2.0

    def get_spread(self) -> float | None:
        """Return the bid-ask spread.

        Returns:
            Spread (ask - bid) or None if either side is empty.
        """
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid is None or best_ask is None:
            return None
        return best_ask - best_bid

    def get_l2_snapshot(self, depth: int = 5) -> dict[str, list[tuple[float, float]]]:
        """Return L2 order book snapshot with aggregated quantities per level.

        Args:
            depth: Number of price levels per side.

        Returns:
            Dict with "bids" and "asks" keys, each a list of (price, total_qty)
            tuples sorted best-to-worst.
        """
        bids: list[tuple[float, float]] = []
        for i, key in enumerate(self._bids.keys()):
            if i >= depth:
                break
            price = -key
            total_qty = sum(o.quantity for o in self._bids[key])
            bids.append((price, total_qty))

        asks: list[tuple[float, float]] = []
        for i, key in enumerate(self._asks.keys()):
            if i >= depth:
                break
            total_qty = sum(o.quantity for o in self._asks[key])
            asks.append((key, total_qty))

        return {"bids": bids, "asks": asks}

    def get_total_volume(self, side: OrderSide) -> float:
        """Return total resting quantity on one side of the book.

        Args:
            side: BUY for bids, SELL for asks.

        Returns:
            Total quantity across all price levels.
        """
        book = self._bids if side == OrderSide.BUY else self._asks
        total = 0.0
        for level in book.values():
            total += sum(o.quantity for o in level)
        return total

    def get_event_log(self) -> list[OrderEvent]:
        """Return the full L3 event log.

        Returns:
            List of all events since last reset.
        """
        return list(self._event_log)


    def get_last_trade_price(self) -> float | None:
        """Get the price of the most recent trade, or None if no trades.
        
        Returns:
            Price of the last trade, or None if no trades have occurred.
        """
        # Scan event log in reverse for the most recent trade
        for event in reversed(self._event_log):
            if event.event_type == "trade":
                return event.price
        return None

    def set_timestamp(self, timestamp: Timestamp) -> None:
        """Set the current timestamp for event logging.

        Args:
            timestamp: Current step number.
        """
        self._timestamp = timestamp

    def reset(self, fundamental_price: float) -> None:
        """Reset the order book and seed with initial liquidity.

        Places ORDERBOOK_SEED_LEVELS bid and ask levels symmetrically around
        the fundamental price, each with ORDERBOOK_SEED_QUANTITY shares.

        Args:
            fundamental_price: The starting fundamental price for this asset.

        Source: PLAN Part 3, lines 162-166
        """
        self._bids.clear()
        self._asks.clear()
        self._order_index.clear()
        self._order_side.clear()
        self._event_log.clear()
        self._next_order_id = 0
        self._next_trade_id = 0
        self._timestamp = 0

        # Round fundamental price to tick to ensure symmetric seeding
        fundamental_price = self._round_to_tick(fundamental_price)

        # Seed the book with resting orders around fundamental price
        for i in range(1, ORDERBOOK_SEED_LEVELS + 1):
            # Bid levels below fundamental price
            bid_price = self._round_to_tick(fundamental_price - i * self.tick_size)
            bid_order = Order(
                order_id=self._get_next_order_id(),
                agent_id=SYSTEM_AGENT_ID,
                asset_id=self.asset_id,
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                price=bid_price,
                quantity=float(ORDERBOOK_SEED_QUANTITY),
                timestamp=0,
            )
            self._insert_limit_order(bid_order)

            # Ask levels above fundamental price
            ask_price = self._round_to_tick(fundamental_price + i * self.tick_size)
            ask_order = Order(
                order_id=self._get_next_order_id(),
                agent_id=SYSTEM_AGENT_ID,
                asset_id=self.asset_id,
                order_type=OrderType.LIMIT,
                side=OrderSide.SELL,
                price=ask_price,
                quantity=float(ORDERBOOK_SEED_QUANTITY),
                timestamp=0,
            )
            self._insert_limit_order(ask_order)

    @property
    def num_orders(self) -> int:
        """Total number of resting orders in the book."""
        return len(self._order_index)

    def generate_order_id(self) -> OrderID:
        """Generate the next unique order ID.

        Returns:
            A unique order ID.
        """
        return self._get_next_order_id()

    # -----------------------------------------------------------------------
    # Private: Order Processing
    # -----------------------------------------------------------------------

    def _process_limit_order(self, order: Order) -> list[Trade]:
        """Process a LIMIT order: match what crosses, rest the remainder.

        Args:
            order: A LIMIT order with rounded price.

        Returns:
            List of trades from any immediate matching.
        """
        trades = self._match_order(order)

        # If there's remaining quantity, insert into the book
        remaining = order.quantity - sum(t.quantity for t in trades)
        if remaining > 1e-12:
            resting_order = Order(
                order_id=order.order_id,
                agent_id=order.agent_id,
                asset_id=order.asset_id,
                order_type=order.order_type,
                side=order.side,
                price=order.price,
                quantity=remaining,
                timestamp=order.timestamp,
            )
            self._insert_limit_order(resting_order)

        return trades

    def _process_market_order(self, order: Order) -> list[Trade]:
        """Process a MARKET order: match against resting orders.

        If the book is empty on the opposite side, returns no trades and
        logs a warning.

        Args:
            order: A MARKET order.

        Returns:
            List of trades (may be empty if book is empty).

        Source: PLAN Part 3, lines 172-173
        """
        opposite_book = self._asks if order.side == OrderSide.BUY else self._bids
        if not opposite_book:
            logger.warning(
                "Market order on empty book: asset=%d, side=%s, qty=%.2f",
                self.asset_id,
                order.side.value,
                order.quantity,
            )
            return []

        return self._match_order(order)

    def _process_ioc_order(self, order: Order) -> list[Trade]:
        """Process an IOC order: match what's available, cancel the rest.

        Args:
            order: An IOC order.

        Returns:
            List of trades from immediate matching.
        """
        trades = self._match_order(order)
        # IOC: any unfilled portion is cancelled, not rested
        remaining = order.quantity - sum(t.quantity for t in trades)
        if remaining > 1e-12:
            self._log_event(
                "EXPIRE",
                Order(
                    order_id=order.order_id,
                    agent_id=order.agent_id,
                    asset_id=order.asset_id,
                    order_type=order.order_type,
                    side=order.side,
                    price=order.price,
                    quantity=remaining,
                    timestamp=order.timestamp,
                ),
            )
        return trades

    def _process_cancel(self, order: Order) -> None:
        """Process a CANCEL order.

        Args:
            order: A CANCEL order. The order_id field specifies which to cancel.
        """
        cancelled = self.cancel_order(order.order_id)
        if not cancelled:
            logger.debug("Cancel failed: order_id=%d not found in book", order.order_id)

    # -----------------------------------------------------------------------
    # Private: Matching Engine
    # -----------------------------------------------------------------------

    def _match_order(self, incoming: Order) -> list[Trade]:
        """Match an incoming order against the opposite side of the book.

        Uses price-time priority: best price first, then FIFO within level.

        Args:
            incoming: The incoming order to match.

        Returns:
            List of trades produced.

        Source: PLAN Part 3, line 156
        """
        trades: list[Trade] = []
        remaining_qty = incoming.quantity

        if incoming.side == OrderSide.BUY:
            book = self._asks
            while remaining_qty > 1e-12 and book:
                best_key = book.keys()[0]
                # Skip empty levels left by cancellations
                if not book[best_key]:
                    del book[best_key]
                    continue
                best_price = best_key
                if incoming.order_type in (
                    OrderType.LIMIT,
                    OrderType.IOC,
                ) and best_price > incoming.price:
                    break
                remaining_qty, new_trades = self._match_at_level(
                    incoming, book, best_key, remaining_qty, OrderSide.BUY
                )
                trades.extend(new_trades)
        else:
            book = self._bids
            while remaining_qty > 1e-12 and book:
                best_key = book.keys()[0]
                # Skip empty levels left by cancellations
                if not book[best_key]:
                    del book[best_key]
                    continue
                best_price = -best_key
                if incoming.order_type in (
                    OrderType.LIMIT,
                    OrderType.IOC,
                ) and best_price < incoming.price:
                    break
                remaining_qty, new_trades = self._match_at_level(
                    incoming, book, best_key, remaining_qty, OrderSide.SELL
                )
                trades.extend(new_trades)

        return trades

    def _match_at_level(
        self,
        incoming: Order,
        book: SortedDict[float, deque[Order]],
        price_key: float,
        remaining_qty: float,
        incoming_side: OrderSide,
    ) -> tuple[float, list[Trade]]:
        """Match an incoming order against all resting orders at one price level.

        Args:
            incoming: The incoming aggressive order.
            book: The opposite-side book (asks for buy, bids for sell).
            price_key: The SortedDict key for this price level.
            remaining_qty: Quantity left to fill.
            incoming_side: Side of the incoming order.

        Returns:
            Tuple of (remaining_qty, trades_at_this_level).
        """
        trades: list[Trade] = []
        level = book[price_key]

        while remaining_qty > 1e-12 and level:
            resting = level[0]
            fill_qty = min(remaining_qty, resting.quantity)

            # Trade price = resting (maker) order's price in both directions
            trade_price = resting.price
            if incoming_side == OrderSide.BUY:
                buyer_id = incoming.agent_id
                seller_id = resting.agent_id
                buyer_order_id = incoming.order_id
                seller_order_id = resting.order_id
            else:
                buyer_id = resting.agent_id
                seller_id = incoming.agent_id
                buyer_order_id = resting.order_id
                seller_order_id = incoming.order_id

            # Compute fee
            trade_value = trade_price * fill_qty
            fee = trade_value * self.fee_rate

            trade = Trade(
                trade_id=self._get_next_trade_id(),
                asset_id=self.asset_id,
                price=trade_price,
                quantity=fill_qty,
                buyer_agent_id=buyer_id,
                seller_agent_id=seller_id,
                buyer_order_id=buyer_order_id,
                seller_order_id=seller_order_id,
                fee=fee,
                timestamp=self._timestamp,
            )
            trades.append(trade)
            self._log_event(
                "TRADE",
                incoming,
                details={
                    "trade_id": trade.trade_id,
                    "counterparty": resting.agent_id,
                    "fill_qty": fill_qty,
                    "trade_price": trade_price,
                },
            )

            remaining_qty -= fill_qty

            # Update or remove resting order
            new_resting_qty = resting.quantity - fill_qty
            if new_resting_qty <= 1e-12:
                # Fully filled: remove from level and both index dicts.
                # Unguarded — these dicts must always be in sync; a KeyError
                # here exposes a real bug (e.g. order ID namespace collision).
                level.popleft()
                del self._order_index[resting.order_id]
                del self._order_side[resting.order_id]
            else:
                # Partially filled: update quantity in place
                updated = Order(
                    order_id=resting.order_id,
                    agent_id=resting.agent_id,
                    asset_id=resting.asset_id,
                    order_type=resting.order_type,
                    side=resting.side,
                    price=resting.price,
                    quantity=new_resting_qty,
                    timestamp=resting.timestamp,
                )
                level[0] = updated
                self._order_index[resting.order_id] = updated

        # Remove empty price level
        if not level:
            del book[price_key]

        return remaining_qty, trades

    # -----------------------------------------------------------------------
    # Private: Insertion
    # -----------------------------------------------------------------------

    def _insert_limit_order(self, order: Order) -> None:
        """Insert a limit order into the appropriate side of the book.

        Args:
            order: A limit order to rest in the book.
        """
        if order.side == OrderSide.BUY:
            key = -order.price  # negate for descending sort
            book = self._bids
        else:
            key = order.price
            book = self._asks

        if key not in book:
            book[key] = deque()
        book[key].append(order)

        self._order_index[order.order_id] = order
        self._order_side[order.order_id] = order.side

    # -----------------------------------------------------------------------
    # Private: Utilities
    # -----------------------------------------------------------------------

    def _round_to_tick(self, price: float) -> float:
        """Round a price to the nearest tick size.

        Source: PLAN Part 3, lines 168-170

        Args:
            price: Raw price value.

        Returns:
            Price rounded to nearest tick_size.
        """
        return round(price / self.tick_size) * self.tick_size

    def _get_next_order_id(self) -> OrderID:
        """Generate and return the next unique order ID."""
        oid = self._next_order_id
        self._next_order_id += 1
        return oid

    def _get_next_trade_id(self) -> int:
        """Generate and return the next unique trade ID."""
        tid = self._next_trade_id
        self._next_trade_id += 1
        return tid

    def _log_event(
        self,
        event_type: str,
        order: Order,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Append an event to the L3 log.

        Args:
            event_type: One of "SUBMIT", "CANCEL", "TRADE", "EXPIRE".
            order: The order involved.
            details: Optional extra information.
        """
        self._event_log.append(
            OrderEvent(
                timestamp=self._timestamp,
                event_type=event_type,
                order_id=order.order_id,
                agent_id=order.agent_id,
                side=order.side,
                price=order.price,
                quantity=order.quantity,
                details=details or {},
            )
        )
