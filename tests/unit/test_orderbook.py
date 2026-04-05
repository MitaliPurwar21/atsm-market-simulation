"""Unit tests for the order book implementation.

Gate 1: All 18 tests must pass.
Source: PLAN Part 14, Step 5
"""

from __future__ import annotations

import pytest

from atsm.core.constants import ORDERBOOK_SEED_LEVELS, ORDERBOOK_SEED_QUANTITY, SYSTEM_AGENT_ID
from atsm.core.types import Order, OrderSide, OrderType, Trade
from atsm.envs.orderbook import OrderBook


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_order(
    book: OrderBook,
    agent_id: int,
    side: OrderSide,
    price: float,
    quantity: float,
    order_type: OrderType = OrderType.LIMIT,
) -> Order:
    """Helper to create an order with auto-generated ID."""
    return Order(
        order_id=book.generate_order_id(),
        agent_id=agent_id,
        asset_id=book.asset_id,
        order_type=order_type,
        side=side,
        price=price,
        quantity=quantity,
        timestamp=0,
    )


@pytest.fixture
def empty_book() -> OrderBook:
    """An empty order book for asset 0."""
    return OrderBook(asset_id=0, tick_size=0.01, fee_rate=0.001)


@pytest.fixture
def seeded_book() -> OrderBook:
    """An order book seeded at fundamental price 100.0."""
    book = OrderBook(asset_id=0, tick_size=0.01, fee_rate=0.001)
    book.reset(fundamental_price=100.0)
    return book


# ---------------------------------------------------------------------------
# Test 1-4: Reset and seeding
# ---------------------------------------------------------------------------


class TestResetAndSeeding:
    def test_reset_seeds_correct_levels(self, seeded_book: OrderBook) -> None:
        """After reset, book has SEED_LEVELS bid and ask levels."""
        snapshot = seeded_book.get_l2_snapshot(depth=ORDERBOOK_SEED_LEVELS)
        assert len(snapshot["bids"]) == ORDERBOOK_SEED_LEVELS
        assert len(snapshot["asks"]) == ORDERBOOK_SEED_LEVELS

    def test_reset_seeds_correct_quantities(self, seeded_book: OrderBook) -> None:
        """Each seed level has SEED_QUANTITY shares."""
        snapshot = seeded_book.get_l2_snapshot(depth=ORDERBOOK_SEED_LEVELS)
        for _price, qty in snapshot["bids"]:
            assert qty == ORDERBOOK_SEED_QUANTITY
        for _price, qty in snapshot["asks"]:
            assert qty == ORDERBOOK_SEED_QUANTITY

    def test_reset_seeds_symmetric_around_fundamental(self, seeded_book: OrderBook) -> None:
        """Bid levels are below 100.0, ask levels are above 100.0."""
        snapshot = seeded_book.get_l2_snapshot(depth=ORDERBOOK_SEED_LEVELS)
        for price, _qty in snapshot["bids"]:
            assert price < 100.0
        for price, _qty in snapshot["asks"]:
            assert price > 100.0

    def test_seed_orders_total_count(self, seeded_book: OrderBook) -> None:
        """Seed creates exactly 2 * SEED_LEVELS resting orders."""
        assert seeded_book.num_orders == 2 * ORDERBOOK_SEED_LEVELS


# ---------------------------------------------------------------------------
# Test 5-6: Tick size rounding
# ---------------------------------------------------------------------------


class TestTickRounding:
    def test_price_rounded_to_tick(self, empty_book: OrderBook) -> None:
        """Incoming prices are rounded to tick_size=0.01."""
        order = make_order(empty_book, agent_id=1, side=OrderSide.BUY, price=99.999, quantity=10)
        empty_book.submit_order(order)
        best_bid = empty_book.get_best_bid()
        assert best_bid == pytest.approx(100.0, abs=1e-10)

    def test_price_rounding_prevents_phantom_levels(self, empty_book: OrderBook) -> None:
        """Two orders at nearly the same price land on the same level."""
        o1 = make_order(empty_book, agent_id=1, side=OrderSide.BUY, price=99.991, quantity=5)
        o2 = make_order(empty_book, agent_id=2, side=OrderSide.BUY, price=99.993, quantity=5)
        empty_book.submit_order(o1)
        empty_book.submit_order(o2)
        snapshot = empty_book.get_l2_snapshot(depth=10)
        # Both round to 99.99 (within same tick), so only 1 price level
        assert len(snapshot["bids"]) == 1
        assert snapshot["bids"][0][1] == 10.0  # total qty


# ---------------------------------------------------------------------------
# Test 7-9: LIMIT order matching
# ---------------------------------------------------------------------------


class TestLimitOrders:
    def test_limit_buy_matches_resting_ask(self, empty_book: OrderBook) -> None:
        """A buy LIMIT at or above the ask should trade."""
        ask = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=10)
        empty_book.submit_order(ask)

        buy = make_order(empty_book, agent_id=2, side=OrderSide.BUY, price=100.0, quantity=5)
        trades = empty_book.submit_order(buy)

        assert len(trades) == 1
        assert trades[0].quantity == 5.0
        assert trades[0].price == 100.0

    def test_limit_buy_below_ask_rests(self, empty_book: OrderBook) -> None:
        """A buy LIMIT below the best ask should rest without trading."""
        ask = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=10)
        empty_book.submit_order(ask)

        buy = make_order(empty_book, agent_id=2, side=OrderSide.BUY, price=99.50, quantity=5)
        trades = empty_book.submit_order(buy)

        assert len(trades) == 0
        assert empty_book.get_best_bid() == pytest.approx(99.50)

    def test_limit_partial_fill(self, empty_book: OrderBook) -> None:
        """A LIMIT order that partially fills rests the remainder."""
        ask = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=5)
        empty_book.submit_order(ask)

        buy = make_order(empty_book, agent_id=2, side=OrderSide.BUY, price=100.0, quantity=10)
        trades = empty_book.submit_order(buy)

        assert len(trades) == 1
        assert trades[0].quantity == 5.0
        # Remaining 5 should rest as a bid
        assert empty_book.get_best_bid() == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Test 10-11: MARKET order
# ---------------------------------------------------------------------------


class TestMarketOrders:
    def test_market_buy_matches_best_ask(self, empty_book: OrderBook) -> None:
        """A MARKET buy matches against the best ask."""
        ask = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=10)
        empty_book.submit_order(ask)

        market = make_order(
            empty_book, agent_id=2, side=OrderSide.BUY, price=0.0, quantity=5, order_type=OrderType.MARKET
        )
        trades = empty_book.submit_order(market)

        assert len(trades) == 1
        assert trades[0].quantity == 5.0

    def test_market_on_empty_book_no_trades(self, empty_book: OrderBook) -> None:
        """A MARKET order on an empty book returns no trades."""
        market = make_order(
            empty_book, agent_id=1, side=OrderSide.BUY, price=0.0, quantity=10, order_type=OrderType.MARKET
        )
        trades = empty_book.submit_order(market)
        assert len(trades) == 0


# ---------------------------------------------------------------------------
# Test 12: IOC order
# ---------------------------------------------------------------------------


class TestIOCOrders:
    def test_ioc_fills_available_cancels_rest(self, empty_book: OrderBook) -> None:
        """An IOC order fills what's available and cancels the remainder."""
        ask = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=5)
        empty_book.submit_order(ask)

        ioc = make_order(
            empty_book, agent_id=2, side=OrderSide.BUY, price=100.0, quantity=10, order_type=OrderType.IOC
        )
        trades = empty_book.submit_order(ioc)

        assert len(trades) == 1
        assert trades[0].quantity == 5.0
        # IOC remainder should NOT rest in the book
        assert empty_book.get_best_bid() is None


# ---------------------------------------------------------------------------
# Test 13-14: CANCEL order
# ---------------------------------------------------------------------------


class TestCancelOrders:
    def test_cancel_removes_order(self, empty_book: OrderBook) -> None:
        """Cancelling an order removes it from the book."""
        order = make_order(empty_book, agent_id=1, side=OrderSide.BUY, price=99.0, quantity=10)
        empty_book.submit_order(order)
        assert empty_book.get_best_bid() is not None

        result = empty_book.cancel_order(order.order_id)
        assert result is True
        assert empty_book.get_best_bid() is None

    def test_cancel_nonexistent_returns_false(self, empty_book: OrderBook) -> None:
        """Cancelling a non-existent order returns False."""
        result = empty_book.cancel_order(9999)
        assert result is False


# ---------------------------------------------------------------------------
# Test 15: Transaction fees
# ---------------------------------------------------------------------------


class TestFees:
    def test_fee_calculated_correctly(self, empty_book: OrderBook) -> None:
        """Fee = trade_value * fee_rate."""
        ask = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=10)
        empty_book.submit_order(ask)

        buy = make_order(empty_book, agent_id=2, side=OrderSide.BUY, price=100.0, quantity=10)
        trades = empty_book.submit_order(buy)

        assert len(trades) == 1
        expected_fee = 100.0 * 10 * 0.001  # price * qty * fee_rate = 1.0
        assert trades[0].fee == pytest.approx(expected_fee)


# ---------------------------------------------------------------------------
# Test 16-17: Price-time priority
# ---------------------------------------------------------------------------


class TestPriceTimePriority:
    def test_fifo_within_same_price_level(self, empty_book: OrderBook) -> None:
        """Earlier orders at the same price level are filled first."""
        ask1 = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=5)
        ask2 = make_order(empty_book, agent_id=2, side=OrderSide.SELL, price=100.0, quantity=5)
        empty_book.submit_order(ask1)
        empty_book.submit_order(ask2)

        buy = make_order(empty_book, agent_id=3, side=OrderSide.BUY, price=100.0, quantity=5)
        trades = empty_book.submit_order(buy)

        assert len(trades) == 1
        assert trades[0].seller_agent_id == 1  # agent 1 was first

    def test_best_price_matched_first(self, empty_book: OrderBook) -> None:
        """Better-priced resting orders are matched before worse-priced ones."""
        ask_expensive = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=101.0, quantity=5)
        ask_cheap = make_order(empty_book, agent_id=2, side=OrderSide.SELL, price=100.0, quantity=5)
        empty_book.submit_order(ask_expensive)
        empty_book.submit_order(ask_cheap)

        buy = make_order(
            empty_book, agent_id=3, side=OrderSide.BUY, price=101.0, quantity=5
        )
        trades = empty_book.submit_order(buy)

        assert len(trades) == 1
        assert trades[0].price == pytest.approx(100.0)  # cheaper ask matched first
        assert trades[0].seller_agent_id == 2


# ---------------------------------------------------------------------------
# Test 18: L3 event log
# ---------------------------------------------------------------------------


class TestEventLog:
    def test_events_logged_for_submission_and_trade(self, empty_book: OrderBook) -> None:
        """Submissions and trades are logged in the L3 event log."""
        ask = make_order(empty_book, agent_id=1, side=OrderSide.SELL, price=100.0, quantity=5)
        empty_book.submit_order(ask)

        buy = make_order(empty_book, agent_id=2, side=OrderSide.BUY, price=100.0, quantity=5)
        empty_book.submit_order(buy)

        events = empty_book.get_event_log()
        event_types = [e.event_type for e in events]
        assert "SUBMIT" in event_types
        assert "TRADE" in event_types
