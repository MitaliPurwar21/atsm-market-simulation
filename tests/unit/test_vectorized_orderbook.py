"""Tests for the GPU-vectorized order book.

Verifies state initialization, price-to-level mapping, seeding,
matching engine (MARKET, LIMIT, IOC), cancel-and-replace, pro-rata
fill deduction, and re-centering.
"""

from __future__ import annotations

import pytest
import torch

from atsm.envs.vectorized_orderbook import (
    ASK,
    BID,
    GRID_PAD,
    TOTAL_LEVELS,
    USABLE_LEVELS,
    VectorizedOrderBook,
)


# -----------------------------------------------------------------------
# Init and shapes
# -----------------------------------------------------------------------


class TestOrderBookInit:
    def test_shapes(self) -> None:
        book = VectorizedOrderBook(
            batch_size=4, num_assets=2, num_agents=3, tick_size=0.01,
        )
        assert book.levels.shape == (4, 2, 2, TOTAL_LEVELS)
        assert book.agent_resting.shape == (4, 3, 2, 2, TOTAL_LEVELS)
        assert book.anchor_prices.shape == (4, 2)
        assert book.offsets.shape == (4, 2)

    def test_initial_zeros(self) -> None:
        book = VectorizedOrderBook(
            batch_size=4, num_assets=2, num_agents=3, tick_size=0.01,
        )
        assert book.levels.sum() == 0.0
        assert book.agent_resting.sum() == 0.0

    def test_offsets_start_at_grid_pad(self) -> None:
        book = VectorizedOrderBook(
            batch_size=2, num_assets=1, num_agents=1, tick_size=0.01,
        )
        assert (book.offsets == GRID_PAD).all()


# -----------------------------------------------------------------------
# Price-to-level mapping
# -----------------------------------------------------------------------


class TestPriceToLevel:
    def test_ask_level_best_ask(self) -> None:
        """anchor + 1 tick → ask level = offset (best ask)."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.anchor_prices[0, 0] = 100.0
        price = torch.tensor([100.01])
        level = book.price_to_ask_level(price, asset=0)
        assert level.item() == GRID_PAD

    def test_bid_level_best_bid(self) -> None:
        """anchor - 1 tick → bid level = offset (best bid)."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.anchor_prices[0, 0] = 100.0
        price = torch.tensor([99.99])
        level = book.price_to_bid_level(price, asset=0)
        assert level.item() == GRID_PAD

    def test_ask_deeper_level(self) -> None:
        """anchor + 3 ticks → ask level = offset + 2."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.anchor_prices[0, 0] = 100.0
        price = torch.tensor([100.03])
        level = book.price_to_ask_level(price, asset=0)
        assert level.item() == GRID_PAD + 2

    def test_off_grid_clamped(self) -> None:
        """Price far from anchor clamps to valid range."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.anchor_prices[0, 0] = 100.0
        price = torch.tensor([200.0])
        level = book.price_to_ask_level(price, asset=0)
        assert 0 <= level.item() < TOTAL_LEVELS

    def test_batch_consistency(self) -> None:
        """Different envs with same anchor produce same levels."""
        book = VectorizedOrderBook(
            batch_size=3, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.anchor_prices[:, 0] = 100.0
        price = torch.tensor([100.05, 100.05, 100.05])
        levels = book.price_to_ask_level(price, asset=0)
        assert (levels == levels[0]).all()


# -----------------------------------------------------------------------
# Seeding
# -----------------------------------------------------------------------


class TestSeeding:
    def test_seed_creates_liquidity(self) -> None:
        book = VectorizedOrderBook(
            batch_size=2, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0], [100.0]]))
        book.seed_books(seed_qty=10.0, seed_levels=10)
        o = GRID_PAD
        assert book.levels[0, 0, BID, o:o + 10].sum() == pytest.approx(100.0)
        assert book.levels[0, 0, ASK, o:o + 10].sum() == pytest.approx(100.0)
        assert book.levels[1, 0, BID, o:o + 10].sum() == pytest.approx(100.0)

    def test_seed_is_unowned(self) -> None:
        """Seed liquidity does not appear in agent_resting."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        book.seed_books()
        assert book.agent_resting.sum() == 0.0

    def test_reset_clears_seed(self) -> None:
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        book.seed_books()
        assert book.levels.sum() > 0
        book.reset(torch.tensor([[100.0]]))
        assert book.levels.sum() == 0.0


# -----------------------------------------------------------------------
# Mid price
# -----------------------------------------------------------------------


class TestMidPrice:
    def test_mid_from_seeded_book(self) -> None:
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        book.seed_books()
        mid = book.get_mid_price(asset=0)
        # Best bid = 100 - 0.01 = 99.99, best ask = 100 + 0.01 = 100.01
        assert mid[0].item() == pytest.approx(100.0, abs=0.001)

    def test_mid_fallback_on_empty(self) -> None:
        """Empty book returns anchor price as mid."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        mid = book.get_mid_price(asset=0)
        assert mid[0].item() == pytest.approx(100.0)


# -----------------------------------------------------------------------
# MARKET order matching
# -----------------------------------------------------------------------


class TestMarketMatching:
    def test_market_buy_fills_asks(self) -> None:
        """MARKET BUY consumes ask levels from best to worst."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 5.0      # best ask at 100.01
        book.levels[0, 0, ASK, o + 1] = 10.0  # next at 100.02
        book.agent_resting[0, 0, 0, ASK, o] = 5.0
        book.agent_resting[0, 0, 0, ASK, o + 1] = 10.0

        filled, vwap, fee = book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([8.0]), fee_rate=0.001,
        )
        assert filled[0].item() == pytest.approx(8.0, abs=0.01)
        expected_vwap = (5 * 100.01 + 3 * 100.02) / 8
        assert vwap[0].item() == pytest.approx(expected_vwap, abs=0.001)
        assert book.levels[0, 0, ASK, o].item() == pytest.approx(0.0, abs=0.01)
        assert book.levels[0, 0, ASK, o + 1].item() == pytest.approx(7.0, abs=0.01)

    def test_market_sell_fills_bids(self) -> None:
        """MARKET SELL consumes bid levels from best to worst."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, BID, o] = 10.0  # best bid at 99.99
        filled, vwap, _ = book.match_market_order(
            asset=0, side=ASK, qty=torch.tensor([5.0]), fee_rate=0.001,
        )
        assert filled[0].item() == pytest.approx(5.0, abs=0.01)
        assert vwap[0].item() == pytest.approx(99.99, abs=0.01)

    def test_market_partial_fill(self) -> None:
        """MARKET with insufficient liquidity fills what's available."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 3.0
        filled, _, _ = book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([10.0]), fee_rate=0.001,
        )
        assert filled[0].item() == pytest.approx(3.0, abs=0.01)

    def test_market_empty_book(self) -> None:
        """MARKET on empty book fills nothing."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        filled, vwap, fee = book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([10.0]), fee_rate=0.001,
        )
        assert filled[0].item() == 0.0
        assert fee[0].item() == 0.0

    def test_pro_rata_deduction(self) -> None:
        """Fills deduct proportionally from all agents at consumed levels."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 10.0
        book.agent_resting[0, 0, 0, ASK, o] = 6.0
        book.agent_resting[0, 1, 0, ASK, o] = 4.0

        book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([5.0]), fee_rate=0.001,
        )
        # 50% consumed → each agent loses 50%
        assert book.agent_resting[0, 0, 0, ASK, o].item() == pytest.approx(3.0, abs=0.01)
        assert book.agent_resting[0, 1, 0, ASK, o].item() == pytest.approx(2.0, abs=0.01)

    def test_fee_calculation(self) -> None:
        """Fee = VWAP * filled_qty * fee_rate."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 100.0
        _, vwap, fee = book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([10.0]), fee_rate=0.001,
        )
        expected_fee = 100.01 * 10.0 * 0.001
        assert fee[0].item() == pytest.approx(expected_fee, abs=0.01)


# -----------------------------------------------------------------------
# LIMIT order matching
# -----------------------------------------------------------------------


class TestLimitMatching:
    def test_limit_buy_crosses_spread(self) -> None:
        """LIMIT BUY at ask price fills resting asks."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 5.0

        filled, _, _ = book.submit_limit_order(
            asset=0, agent_idx=1, side=BID,
            price=torch.tensor([100.01]),
            qty=torch.tensor([8.0]),
            fee_rate=0.001,
        )
        assert filled[0].item() == pytest.approx(5.0, abs=0.01)
        # 3 shares should rest on bid side
        bid_level = book.price_to_bid_level(torch.tensor([100.01]), asset=0)
        assert book.agent_resting[0, 1, 0, BID, bid_level[0]].item() == pytest.approx(
            3.0, abs=0.01,
        )

    def test_limit_below_spread_rests_only(self) -> None:
        """LIMIT BUY below best ask rests without matching."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 5.0

        filled, _, _ = book.submit_limit_order(
            asset=0, agent_idx=1, side=BID,
            price=torch.tensor([99.99]),
            qty=torch.tensor([10.0]),
            fee_rate=0.001,
        )
        assert filled[0].item() == 0.0
        bid_level = book.price_to_bid_level(torch.tensor([99.99]), asset=0)
        assert book.agent_resting[0, 1, 0, BID, bid_level[0]].item() == pytest.approx(
            10.0, abs=0.01,
        )

    def test_limit_sell_crosses_bids(self) -> None:
        """LIMIT SELL at bid price fills resting bids."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, BID, o] = 10.0  # best bid at 99.99

        filled, vwap, _ = book.submit_limit_order(
            asset=0, agent_idx=1, side=ASK,
            price=torch.tensor([99.99]),
            qty=torch.tensor([5.0]),
            fee_rate=0.001,
        )
        assert filled[0].item() == pytest.approx(5.0, abs=0.01)
        assert vwap[0].item() == pytest.approx(99.99, abs=0.01)


# -----------------------------------------------------------------------
# IOC order
# -----------------------------------------------------------------------


class TestIOCOrder:
    def test_ioc_fills_and_discards_remainder(self) -> None:
        """IOC fills crossing portion, does NOT rest unfilled."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 3.0

        filled, _, _ = book.submit_ioc_order(
            asset=0, agent_idx=1, side=BID,
            price=torch.tensor([100.01]),
            qty=torch.tensor([10.0]),
            fee_rate=0.001,
        )
        assert filled[0].item() == pytest.approx(3.0, abs=0.01)
        # Nothing rests — IOC discards the remaining 7
        assert book.agent_resting[0, 1, :, :, :].sum().item() == 0.0


# -----------------------------------------------------------------------
# Cancel
# -----------------------------------------------------------------------


class TestCancel:
    def test_cancel_removes_resting(self) -> None:
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, BID, o] = 10.0
        book.agent_resting[0, 0, 0, BID, o] = 10.0

        book.cancel_agent_orders(agent_idx=0)

        assert book.levels[0, 0, BID, o].item() == 0.0
        assert book.agent_resting[0, 0, 0, BID, o].item() == 0.0

    def test_cancel_preserves_other_agents(self) -> None:
        """Cancelling agent 0 does not affect agent 1."""
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=2, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 15.0
        book.agent_resting[0, 0, 0, ASK, o] = 10.0
        book.agent_resting[0, 1, 0, ASK, o] = 5.0

        book.cancel_agent_orders(agent_idx=0)

        assert book.levels[0, 0, ASK, o].item() == pytest.approx(5.0, abs=0.01)
        assert book.agent_resting[0, 1, 0, ASK, o].item() == pytest.approx(5.0, abs=0.01)
        assert book.agent_resting[0, 0, 0, ASK, o].item() == 0.0


# -----------------------------------------------------------------------
# Re-centering
# -----------------------------------------------------------------------


class TestRecenter:
    def test_no_recenter_within_threshold(self) -> None:
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        old_offset = book.offsets[0, 0].item()
        book.maybe_recenter(torch.tensor([[100.10]]))  # 10 ticks < 50
        assert book.offsets[0, 0].item() == old_offset

    def test_recenter_adjusts_offset(self) -> None:
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        # Drift 60 ticks — triggers re-center
        book.maybe_recenter(torch.tensor([[100.60]]))
        # Offset should have shifted, anchor updated
        assert book.anchor_prices[0, 0].item() == pytest.approx(100.60, abs=0.01)


# -----------------------------------------------------------------------
# L2 snapshot
# -----------------------------------------------------------------------


class TestL2Snapshot:
    def test_snapshot_from_seeded_book(self) -> None:
        book = VectorizedOrderBook(
            batch_size=1, num_assets=1, num_agents=1, tick_size=0.01,
        )
        book.reset(torch.tensor([[100.0]]))
        book.seed_books(seed_qty=10.0, seed_levels=5)
        snap = book.get_l2_snapshot(asset=0, depth=5)
        assert snap.shape == (1, 20)
        # First bid price should be 99.99
        assert snap[0, 0].item() == pytest.approx(99.99, abs=0.001)
        # First bid qty should be 10
        assert snap[0, 1].item() == pytest.approx(10.0, abs=0.01)
        # First ask price should be 100.01
        assert snap[0, 10].item() == pytest.approx(100.01, abs=0.001)
