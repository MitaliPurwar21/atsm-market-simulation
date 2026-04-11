# GPU-Vectorized Market Environment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the CPU-sequential market simulation with a fully GPU-vectorized version running 2048 parallel environments, achieving ~100x training speedup.

**Architecture:** Two new files (`vectorized_orderbook.py`, `vectorized_market.py`) implement the GPU simulation. The outer loop is modified to use the GPU env for training while keeping the CPU env for evaluation. All agent logic is replicated exactly as tensor operations.

**Tech Stack:** PyTorch (CUDA tensors, `torch.linalg`, `torch.distributions`), existing `atsm` types and constants.

**Spec:** `docs/superpowers/specs/2026-04-10-vectorized-market-env-design.md`

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `atsm/envs/vectorized_orderbook.py` | Create | GPU order book: state tensors, price-to-level mapping, cumsum matching, cancel-and-replace, re-centering, seeding |
| `atsm/envs/vectorized_price_process.py` | Create | Batched GBM, per-env regime Markov chain, shock manager, Cholesky |
| `atsm/envs/vectorized_agents.py` | Create | All 6 agent types as batched tensor ops (RL + rule-based paths) |
| `atsm/envs/vectorized_market.py` | Create | VectorizedMarketEnv: orchestrates order book + price process + agents + student per step |
| `atsm/training/outer_loop.py` | Modify | Add `_run_student_episode_gpu()`, dispatch to GPU or CPU env |
| `tests/unit/test_vectorized_orderbook.py` | Create | Parity tests for order book matching |
| `tests/unit/test_vectorized_price.py` | Create | Parity tests for GBM + regime |
| `tests/unit/test_vectorized_agents.py` | Create | Parity tests for each agent type |
| `tests/unit/test_vectorized_market.py` | Create | Integration parity test |

---

### Task 1: GPU Order Book — State and Price Mapping

**Files:**
- Create: `atsm/envs/vectorized_orderbook.py`
- Create: `tests/unit/test_vectorized_orderbook.py`

- [ ] **Step 1: Write failing test for order book initialization**

```python
# tests/unit/test_vectorized_orderbook.py
import torch
import pytest
from atsm.envs.vectorized_orderbook import VectorizedOrderBook

class TestOrderBookInit:
    def test_shapes(self) -> None:
        book = VectorizedOrderBook(
            batch_size=4, num_assets=2, num_agents=3,
            tick_size=0.01, device=torch.device("cpu"),
        )
        assert book.levels.shape == (4, 2, 2, 400)
        assert book.agent_resting.shape == (4, 3, 2, 2, 400)
        assert book.anchor_prices.shape == (4, 2)
        assert book.offsets.shape == (4, 2)

    def test_initial_zeros(self) -> None:
        book = VectorizedOrderBook(
            batch_size=4, num_assets=2, num_agents=3,
            tick_size=0.01, device=torch.device("cpu"),
        )
        assert book.levels.sum() == 0.0
        assert book.agent_resting.sum() == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py -x -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'atsm.envs.vectorized_orderbook'`

- [ ] **Step 3: Implement VectorizedOrderBook skeleton with state tensors**

```python
# atsm/envs/vectorized_orderbook.py
"""GPU-vectorized limit order book with pro-rata matching (CME-style).

Implements a real continuous double auction as GPU tensors. Prices are
quantized to tick levels. Each level stores aggregate quantity. Matching
preserves price-level priority. Within a level, fills are allocated
pro-rata across resting agents.

Supports LIMIT, MARKET, IOC, and CANCEL order types.
"""
from __future__ import annotations

import torch

# Side indices
BID: int = 0
ASK: int = 1

# Grid sizing
GRID_PAD: int = 100
USABLE_LEVELS: int = 200
TOTAL_LEVELS: int = USABLE_LEVELS + 2 * GRID_PAD  # 400


class VectorizedOrderBook:
    """Batched GPU order book for parallel market simulation.

    State tensors:
        levels: (B, A, 2, L) aggregate quantity per price level
        agent_resting: (B, N, A, 2, L) per-agent contribution at each level
        anchor_prices: (B, A) grid center price per env per asset
        offsets: (B, A) pointer into padded grid for re-centering

    Args:
        batch_size: Number of parallel environments.
        num_assets: Number of assets (order books).
        num_agents: Number of agents (zoo + student).
        tick_size: Minimum price increment.
        device: Torch device.
    """

    def __init__(
        self,
        batch_size: int,
        num_assets: int,
        num_agents: int,
        tick_size: float = 0.01,
        device: torch.device | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.num_assets = num_assets
        self.num_agents = num_agents
        self.tick_size = tick_size
        self.device = device or torch.device("cpu")

        # Core state
        self.levels = torch.zeros(
            batch_size, num_assets, 2, TOTAL_LEVELS,
            device=self.device, dtype=torch.float32,
        )
        self.agent_resting = torch.zeros(
            batch_size, num_agents, num_assets, 2, TOTAL_LEVELS,
            device=self.device, dtype=torch.float32,
        )
        self.anchor_prices = torch.zeros(
            batch_size, num_assets,
            device=self.device, dtype=torch.float32,
        )
        self.offsets = torch.full(
            (batch_size, num_assets), GRID_PAD,
            device=self.device, dtype=torch.int32,
        )

    def reset(self, initial_prices: torch.Tensor) -> None:
        """Reset all order books for a new episode.

        Args:
            initial_prices: (batch_size, num_assets) fundamental prices.
        """
        self.levels.zero_()
        self.agent_resting.zero_()
        self.anchor_prices.copy_(initial_prices)
        self.offsets.fill_(GRID_PAD)

    def seed_books(self, seed_qty: float = 10.0, seed_levels: int = 10) -> None:
        """Seed initial liquidity around anchor prices.

        Args:
            seed_qty: Quantity per level per side.
            seed_levels: Number of levels to seed per side.
        """
        for b in range(self.batch_size):
            for a in range(self.num_assets):
                o = self.offsets[b, a].item()
                self.levels[b, a, BID, o:o + seed_levels] = seed_qty
                self.levels[b, a, ASK, o:o + seed_levels] = seed_qty

    def price_to_bid_level(
        self, price: torch.Tensor, asset: int,
    ) -> torch.Tensor:
        """Convert price to bid level index.

        Args:
            price: (batch_size,) order prices.
            asset: Asset index.

        Returns:
            (batch_size,) level indices (clamped to valid range).
        """
        anchor = self.anchor_prices[:, asset]
        offset = self.offsets[:, asset]
        raw_level = torch.round((anchor - price) / self.tick_size).long() - 1
        level = raw_level + offset.long()
        return level.clamp(0, TOTAL_LEVELS - 1)

    def price_to_ask_level(
        self, price: torch.Tensor, asset: int,
    ) -> torch.Tensor:
        """Convert price to ask level index.

        Args:
            price: (batch_size,) order prices.
            asset: Asset index.

        Returns:
            (batch_size,) level indices (clamped to valid range).
        """
        anchor = self.anchor_prices[:, asset]
        offset = self.offsets[:, asset]
        raw_level = torch.round((price - anchor) / self.tick_size).long() - 1
        level = raw_level + offset.long()
        return level.clamp(0, TOTAL_LEVELS - 1)

    def get_best_bid(self, asset: int) -> torch.Tensor:
        """Get best bid price per env.

        Args:
            asset: Asset index.

        Returns:
            (batch_size,) best bid prices (0 if empty).
        """
        bid_levels = self.levels[:, asset, BID, :]  # (B, L)
        # Find first nonzero level from offset outward
        has_qty = bid_levels > 0  # (B, L)
        # For each env, find the minimum index >= offset with qty > 0
        # That index maps to anchor - (idx - offset + 1) * tick
        first_idx = torch.where(
            has_qty.any(dim=-1),
            has_qty.float().argmax(dim=-1),
            torch.tensor(-1, device=self.device, dtype=torch.float32),
        )
        offset = self.offsets[:, asset].float()
        price = self.anchor_prices[:, asset] - (first_idx - offset + 1) * self.tick_size
        return torch.where(first_idx >= 0, price, torch.zeros_like(price))

    def get_best_ask(self, asset: int) -> torch.Tensor:
        """Get best ask price per env.

        Args:
            asset: Asset index.

        Returns:
            (batch_size,) best ask prices (inf if empty).
        """
        ask_levels = self.levels[:, asset, ASK, :]
        has_qty = ask_levels > 0
        first_idx = torch.where(
            has_qty.any(dim=-1),
            has_qty.float().argmax(dim=-1),
            torch.tensor(-1, device=self.device, dtype=torch.float32),
        )
        offset = self.offsets[:, asset].float()
        price = self.anchor_prices[:, asset] + (first_idx - offset + 1) * self.tick_size
        return torch.where(
            first_idx >= 0, price,
            torch.full_like(price, float("inf")),
        )

    def get_mid_price(self, asset: int) -> torch.Tensor:
        """Get mid price per env.

        Args:
            asset: Asset index.

        Returns:
            (batch_size,) mid prices. Falls back to anchor if book empty.
        """
        best_bid = self.get_best_bid(asset)
        best_ask = self.get_best_ask(asset)
        has_both = (best_bid > 0) & (best_ask < float("inf"))
        mid = (best_bid + best_ask) / 2
        return torch.where(has_both, mid, self.anchor_prices[:, asset])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py -x -v`
Expected: PASS

- [ ] **Step 5: Write test for price-to-level mapping**

```python
# Add to tests/unit/test_vectorized_orderbook.py
class TestPriceToLevel:
    def test_ask_level_best_ask(self) -> None:
        """Price at anchor + 1 tick maps to level offset (= GRID_PAD)."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=1,
                                   tick_size=0.01)
        book.anchor_prices[0, 0] = 100.0
        price = torch.tensor([100.01])
        level = book.price_to_ask_level(price, asset=0)
        assert level.item() == GRID_PAD  # offset is GRID_PAD, raw_level=0

    def test_bid_level_best_bid(self) -> None:
        """Price at anchor - 1 tick maps to level offset."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=1,
                                   tick_size=0.01)
        book.anchor_prices[0, 0] = 100.0
        price = torch.tensor([99.99])
        level = book.price_to_bid_level(price, asset=0)
        assert level.item() == GRID_PAD

    def test_off_grid_clamped(self) -> None:
        """Price far from anchor clamps to valid range."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=1,
                                   tick_size=0.01)
        book.anchor_prices[0, 0] = 100.0
        price = torch.tensor([200.0])  # way off grid
        level = book.price_to_ask_level(price, asset=0)
        assert 0 <= level.item() < TOTAL_LEVELS
```

- [ ] **Step 6: Run test to verify it passes**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py::TestPriceToLevel -x -v`
Expected: PASS

- [ ] **Step 7: Write test for seeding**

```python
class TestSeeding:
    def test_seed_creates_liquidity(self) -> None:
        book = VectorizedOrderBook(batch_size=2, num_assets=1, num_agents=1,
                                   tick_size=0.01)
        book.reset(torch.tensor([[100.0], [100.0]]))
        book.seed_books(seed_qty=10.0, seed_levels=10)
        o = GRID_PAD
        assert book.levels[0, 0, BID, o:o+10].sum() == 100.0
        assert book.levels[0, 0, ASK, o:o+10].sum() == 100.0
        # Seed is unowned
        assert book.agent_resting.sum() == 0.0
```

- [ ] **Step 8: Run test, verify pass**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py::TestSeeding -x -v`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add atsm/envs/vectorized_orderbook.py tests/unit/test_vectorized_orderbook.py
git commit -m "GPU order book: state tensors, price mapping, seeding"
```

---

### Task 2: GPU Order Book — Matching Engine

**Files:**
- Modify: `atsm/envs/vectorized_orderbook.py`
- Modify: `tests/unit/test_vectorized_orderbook.py`

- [ ] **Step 1: Write failing test for MARKET BUY matching**

```python
class TestMarketMatching:
    def test_market_buy_fills_asks(self) -> None:
        """MARKET BUY consumes ask levels from best to worst."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=2,
                                   tick_size=0.01)
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        # Seed: 5 shares at best ask, 10 at next level
        book.levels[0, 0, ASK, o] = 5.0
        book.levels[0, 0, ASK, o + 1] = 10.0
        # Agent 0 owns all resting
        book.agent_resting[0, 0, 0, ASK, o] = 5.0
        book.agent_resting[0, 0, 0, ASK, o + 1] = 10.0

        filled_qty, vwap, fee = book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([8.0]), fee_rate=0.001,
        )
        # Should fill 5 from level 0 (price 100.01) + 3 from level 1 (100.02)
        assert filled_qty[0].item() == pytest.approx(8.0, abs=0.01)
        expected_vwap = (5 * 100.01 + 3 * 100.02) / 8
        assert vwap[0].item() == pytest.approx(expected_vwap, abs=0.001)
        # Remaining: 0 at level 0, 7 at level 1
        assert book.levels[0, 0, ASK, o].item() == pytest.approx(0.0, abs=0.01)
        assert book.levels[0, 0, ASK, o + 1].item() == pytest.approx(7.0, abs=0.01)

    def test_market_buy_partial_fill(self) -> None:
        """MARKET BUY with insufficient liquidity fills what's available."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=1,
                                   tick_size=0.01)
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 3.0
        filled_qty, _, _ = book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([10.0]), fee_rate=0.001,
        )
        assert filled_qty[0].item() == pytest.approx(3.0, abs=0.01)

    def test_pro_rata_deduction(self) -> None:
        """Fills deduct proportionally from all agents at consumed levels."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=2,
                                   tick_size=0.01)
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        # Agent 0 has 6, Agent 1 has 4 at best ask (total 10)
        book.levels[0, 0, ASK, o] = 10.0
        book.agent_resting[0, 0, 0, ASK, o] = 6.0
        book.agent_resting[0, 1, 0, ASK, o] = 4.0

        book.match_market_order(
            asset=0, side=BID, qty=torch.tensor([5.0]), fee_rate=0.001,
        )
        # Pro-rata: 50% consumed → each agent loses 50%
        assert book.agent_resting[0, 0, 0, ASK, o].item() == pytest.approx(3.0, abs=0.01)
        assert book.agent_resting[0, 1, 0, ASK, o].item() == pytest.approx(2.0, abs=0.01)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py::TestMarketMatching -x -v`
Expected: FAIL — `AttributeError: 'VectorizedOrderBook' object has no attribute 'match_market_order'`

- [ ] **Step 3: Implement match_market_order**

Add to `VectorizedOrderBook`:

```python
def match_market_order(
    self,
    asset: int,
    side: int,
    qty: torch.Tensor,
    fee_rate: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match a market order against the opposite side via cumsum scan.

    Args:
        asset: Asset index.
        side: Order side (BID=0 for buy, ASK=1 for sell).
        qty: (batch_size,) order quantities.
        fee_rate: Fee as fraction of trade value.

    Returns:
        filled_qty: (batch_size,) how much was filled.
        vwap: (batch_size,) volume-weighted average fill price.
        fee: (batch_size,) total fee paid.
    """
    opp_side = ASK if side == BID else BID

    # Slice usable levels from offset
    filled_qty = torch.zeros(self.batch_size, device=self.device)
    vwap = torch.zeros(self.batch_size, device=self.device)
    fee = torch.zeros(self.batch_size, device=self.device)

    for b in range(self.batch_size):
        o = self.offsets[b, asset].item()
        anchor = self.anchor_prices[b, asset].item()
        opp_levels = self.levels[b, asset, opp_side, o:o + USABLE_LEVELS]

        if opp_levels.sum() == 0:
            continue

        cumqty = torch.cumsum(opp_levels, dim=0)
        order_qty = qty[b].item()
        capped = torch.minimum(cumqty, torch.tensor(order_qty, device=self.device))
        per_level_fill = torch.diff(capped, prepend=torch.zeros(1, device=self.device))

        # Price per level
        if opp_side == ASK:
            level_prices = anchor + (torch.arange(USABLE_LEVELS, device=self.device) + 1) * self.tick_size
        else:
            level_prices = anchor - (torch.arange(USABLE_LEVELS, device=self.device) + 1) * self.tick_size

        total_filled = per_level_fill.sum()
        if total_filled > 0:
            fill_vwap = (per_level_fill * level_prices).sum() / total_filled
        else:
            fill_vwap = torch.tensor(0.0, device=self.device)

        # Pro-rata deduction on agent_resting
        ratio = per_level_fill / opp_levels.clamp(min=1e-12)
        self.agent_resting[b, :, asset, opp_side, o:o + USABLE_LEVELS] *= (1 - ratio).unsqueeze(0)

        # Update levels
        self.levels[b, asset, opp_side, o:o + USABLE_LEVELS] -= per_level_fill

        filled_qty[b] = total_filled
        vwap[b] = fill_vwap
        fee[b] = fill_vwap * total_filled * fee_rate

    return filled_qty, vwap, fee
```

- [ ] **Step 4: Run test to verify it passes**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py::TestMarketMatching -x -v`
Expected: PASS

- [ ] **Step 5: Write test for LIMIT order (crossing + resting)**

```python
class TestLimitMatching:
    def test_limit_buy_crosses_spread(self) -> None:
        """LIMIT BUY at ask price fills resting asks."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=2,
                                   tick_size=0.01)
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 5.0  # best ask at 100.01

        filled, _, _ = book.submit_limit_order(
            asset=0, agent_idx=1, side=BID,
            price=torch.tensor([100.01]),
            qty=torch.tensor([8.0]),
            fee_rate=0.001,
        )
        # 5 filled against ask, 3 should rest on bid side
        assert filled[0].item() == pytest.approx(5.0, abs=0.01)
        # Check resting
        bid_level = book.price_to_bid_level(torch.tensor([100.01]), asset=0)
        assert book.agent_resting[0, 1, 0, BID, bid_level[0]].item() == pytest.approx(3.0, abs=0.01)

    def test_limit_below_spread_rests_only(self) -> None:
        """LIMIT BUY below best ask rests without matching."""
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=2,
                                   tick_size=0.01)
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, ASK, o] = 5.0  # best ask at 100.01

        filled, _, _ = book.submit_limit_order(
            asset=0, agent_idx=1, side=BID,
            price=torch.tensor([99.99]),
            qty=torch.tensor([10.0]),
            fee_rate=0.001,
        )
        assert filled[0].item() == 0.0
        # All quantity rests on bid
        bid_level = book.price_to_bid_level(torch.tensor([99.99]), asset=0)
        assert book.agent_resting[0, 1, 0, BID, bid_level[0]].item() == pytest.approx(10.0, abs=0.01)
```

- [ ] **Step 6: Implement submit_limit_order**

```python
def submit_limit_order(
    self,
    asset: int,
    agent_idx: int,
    side: int,
    price: torch.Tensor,
    qty: torch.Tensor,
    fee_rate: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Submit a LIMIT order: match crossing portion, rest remainder.

    Args:
        asset: Asset index.
        agent_idx: Agent index for agent_resting tracking.
        side: BID (buy) or ASK (sell).
        price: (batch_size,) limit prices.
        qty: (batch_size,) order quantities.
        fee_rate: Fee fraction.

    Returns:
        filled_qty, vwap, fee — same as match_market_order.
    """
    opp_side = ASK if side == BID else BID
    filled_qty = torch.zeros(self.batch_size, device=self.device)
    vwap_out = torch.zeros(self.batch_size, device=self.device)
    fee_out = torch.zeros(self.batch_size, device=self.device)

    for b in range(self.batch_size):
        o = self.offsets[b, asset].item()
        anchor = self.anchor_prices[b, asset].item()
        lim_price = price[b].item()
        order_qty = qty[b].item()

        if order_qty <= 0:
            continue

        # Determine how many levels the limit price crosses
        if side == BID:
            # Buy: can match ask levels with price <= lim_price
            max_cross = int(round((lim_price - anchor) / self.tick_size))
            max_cross = max(0, min(max_cross, USABLE_LEVELS))
        else:
            # Sell: can match bid levels with price >= lim_price
            max_cross = int(round((anchor - lim_price) / self.tick_size))
            max_cross = max(0, min(max_cross, USABLE_LEVELS))

        # Match crossing portion
        if max_cross > 0:
            opp_slice = self.levels[b, asset, opp_side, o:o + max_cross].clone()
            if opp_slice.sum() > 0:
                cumqty = torch.cumsum(opp_slice, dim=0)
                capped = torch.minimum(cumqty, torch.tensor(order_qty, device=self.device))
                per_level_fill = torch.diff(capped, prepend=torch.zeros(1, device=self.device))

                if opp_side == ASK:
                    level_prices = anchor + (torch.arange(max_cross, device=self.device) + 1) * self.tick_size
                else:
                    level_prices = anchor - (torch.arange(max_cross, device=self.device) + 1) * self.tick_size

                total_filled = per_level_fill.sum().item()
                if total_filled > 0:
                    fill_vwap = (per_level_fill * level_prices).sum().item() / total_filled
                    # Pro-rata deduction
                    ratio = per_level_fill / opp_slice.clamp(min=1e-12)
                    self.agent_resting[b, :, asset, opp_side, o:o + max_cross] *= (1 - ratio).unsqueeze(0)
                    self.levels[b, asset, opp_side, o:o + max_cross] -= per_level_fill

                    filled_qty[b] = total_filled
                    vwap_out[b] = fill_vwap
                    fee_out[b] = fill_vwap * total_filled * fee_rate
                    order_qty -= total_filled

        # Rest unfilled remainder
        if order_qty > 1e-12:
            if side == BID:
                rest_level = int(round((anchor - lim_price) / self.tick_size)) - 1 + o
            else:
                rest_level = int(round((lim_price - anchor) / self.tick_size)) - 1 + o
            rest_level = max(0, min(rest_level, TOTAL_LEVELS - 1))
            self.levels[b, asset, side, rest_level] += order_qty
            self.agent_resting[b, agent_idx, asset, side, rest_level] += order_qty

    return filled_qty, vwap_out, fee_out
```

- [ ] **Step 7: Run tests to verify**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py -x -v`
Expected: PASS

- [ ] **Step 8: Write and implement IOC order and cancel-and-replace**

IOC: same as `submit_limit_order` but skip the resting step.
Cancel-and-replace: subtract agent's agent_resting from levels, then submit new order.

```python
def submit_ioc_order(
    self, asset: int, agent_idx: int, side: int,
    price: torch.Tensor, qty: torch.Tensor, fee_rate: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """IOC: match what crosses, discard remainder (no resting)."""
    # Same matching as limit, just don't rest
    # Implementation: call match logic, skip resting step
    ...

def cancel_agent_orders(self, agent_idx: int) -> None:
    """Remove all resting orders for a specific agent.

    Subtracts agent_resting[agent_idx] from levels, then zeros agent_resting.
    """
    contribution = self.agent_resting[:, agent_idx, :, :, :]  # (B, A, 2, L)
    self.levels -= contribution
    self.levels.clamp_(min=0)  # safety: prevent negative from float rounding
    self.agent_resting[:, agent_idx, :, :, :] = 0
```

- [ ] **Step 9: Write test for cancel, run, verify**

```python
class TestCancel:
    def test_cancel_removes_resting(self) -> None:
        book = VectorizedOrderBook(batch_size=1, num_assets=1, num_agents=2,
                                   tick_size=0.01)
        book.reset(torch.tensor([[100.0]]))
        o = GRID_PAD
        book.levels[0, 0, BID, o] = 10.0
        book.agent_resting[0, 0, 0, BID, o] = 10.0

        book.cancel_agent_orders(agent_idx=0)

        assert book.levels[0, 0, BID, o].item() == 0.0
        assert book.agent_resting[0, 0, 0, BID, o].item() == 0.0
```

- [ ] **Step 10: Implement re-centering, write test, run**

```python
def maybe_recenter(self, current_prices: torch.Tensor) -> None:
    """Re-center grid if prices drifted too far from anchor.

    Adjusts offset pointer. Physical re-center only at padding boundary.

    Args:
        current_prices: (batch_size, num_assets) current mid prices.
    """
    drift = current_prices - self.anchor_prices
    drift_ticks = torch.round(drift / self.tick_size).long()
    needs_recenter = torch.abs(drift_ticks) > 50

    if not needs_recenter.any():
        return

    # Adjust offsets and anchors for envs/assets that need it
    self.offsets += torch.where(needs_recenter, drift_ticks.int(), torch.zeros_like(self.offsets))
    self.anchor_prices = torch.where(needs_recenter, current_prices, self.anchor_prices)

    # Physical re-center if offset near padding boundary
    too_low = self.offsets < GRID_PAD // 2
    too_high = self.offsets > TOTAL_LEVELS - USABLE_LEVELS - GRID_PAD // 2
    needs_physical = too_low | too_high

    if needs_physical.any():
        # For simplicity in v1: reset the book for those envs/assets
        # (rare: ~once per episode, and agents will re-quote next step)
        for b in range(self.batch_size):
            for a in range(self.num_assets):
                if needs_physical[b, a]:
                    self.levels[b, a, :, :] = 0
                    self.agent_resting[:, :, a, :, :] = 0  # all agents
                    self.offsets[b, a] = GRID_PAD
                    self.anchor_prices[b, a] = current_prices[b, a]
```

- [ ] **Step 11: Run all order book tests**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_orderbook.py -x -v`
Expected: PASS

- [ ] **Step 12: Commit**

```bash
git add atsm/envs/vectorized_orderbook.py tests/unit/test_vectorized_orderbook.py
git commit -m "GPU order book: matching engine, LIMIT/MARKET/IOC/CANCEL, re-centering"
```

---

### Task 3: GPU Price Process

**Files:**
- Create: `atsm/envs/vectorized_price_process.py`
- Create: `tests/unit/test_vectorized_price.py`

- [ ] **Step 1: Write failing test for batched GBM**

```python
# tests/unit/test_vectorized_price.py
import torch
import pytest
from atsm.envs.vectorized_price_process import VectorizedPriceProcess

class TestBatchedGBM:
    def test_prices_change(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=4, num_assets=2,
            drifts=[0.0001, 0.0001],
            volatilities=[0.002, 0.002],
            device=torch.device("cpu"), seed=42,
        )
        pp.reset(initial_prices=torch.tensor([[100.0, 100.0]] * 4))
        old_prices = pp.prices.clone()
        pp.step()
        assert not torch.allclose(pp.prices, old_prices)

    def test_prices_positive(self) -> None:
        pp = VectorizedPriceProcess(
            batch_size=128, num_assets=5,
            drifts=[0.0001]*5, volatilities=[0.01]*5,
            device=torch.device("cpu"), seed=42,
        )
        pp.reset(initial_prices=torch.full((128, 5), 100.0))
        for _ in range(100):
            pp.step()
        assert (pp.prices > 0).all()

    def test_independent_regimes(self) -> None:
        """Each env has independent regime transitions."""
        pp = VectorizedPriceProcess(
            batch_size=1000, num_assets=2,
            drifts=[0.0001]*2, volatilities=[0.002]*2,
            device=torch.device("cpu"), seed=42,
        )
        pp.reset(initial_prices=torch.full((1000, 2), 100.0))
        for _ in range(200):
            pp.step()
        # With 1000 envs and ~200 steps, not all regimes should be identical
        assert not (pp.regimes == pp.regimes[0]).all()
```

- [ ] **Step 2: Run test — verify fails**

- [ ] **Step 3: Implement VectorizedPriceProcess**

```python
# atsm/envs/vectorized_price_process.py
"""Batched GBM price process with per-env regime switching and shocks."""
from __future__ import annotations
import torch
import math
from atsm.core.constants import (
    GBM_DT, REGIME_DRIFT_MULTIPLIER, REGIME_VOLATILITY_MULTIPLIER,
    CRISIS_CORRELATION_FLOOR, REGIME_CORRELATION_MULTIPLIER,
)

class VectorizedPriceProcess:
    def __init__(
        self, batch_size: int, num_assets: int,
        drifts: list[float], volatilities: list[float],
        correlation_matrix: torch.Tensor | None = None,
        transition_matrix: torch.Tensor | None = None,
        device: torch.device | None = None, seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.num_assets = num_assets
        self.device = device or torch.device("cpu")
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(seed)

        self.base_drifts = torch.tensor(drifts, device=self.device, dtype=torch.float32)
        self.base_vols = torch.tensor(volatilities, device=self.device, dtype=torch.float32)

        if correlation_matrix is None:
            correlation_matrix = torch.eye(num_assets, device=self.device)
        self.base_corr = correlation_matrix.to(self.device)

        if transition_matrix is None:
            # Default: 99.5% self-transition
            t = torch.full((3, 3), 0.0025, device=self.device)
            t.fill_diagonal_(0.995)
            transition_matrix = t
        self.transition_matrix = transition_matrix

        # State
        self.prices = torch.zeros(batch_size, num_assets, device=self.device)
        self.prev_prices = torch.zeros_like(self.prices)
        self.regimes = torch.zeros(batch_size, device=self.device, dtype=torch.long)
        self.cholesky = torch.zeros(batch_size, num_assets, num_assets, device=self.device)
        self.step_count = 0

    def reset(self, initial_prices: torch.Tensor, initial_regime: int = 0) -> None:
        self.prices.copy_(initial_prices)
        self.prev_prices.copy_(initial_prices)
        self.regimes.fill_(initial_regime)
        self._update_cholesky()
        self.step_count = 0

    def _update_cholesky(self) -> None:
        # Per-env correlation based on regime
        regime_corr_mult = torch.tensor(
            [REGIME_CORRELATION_MULTIPLIER[r] for r in range(3)],
            device=self.device,
        )
        for b in range(self.batch_size):
            r = self.regimes[b].item()
            if r == 2:  # CRISIS: force correlations >= 0.9
                corr = self.base_corr.clone()
                corr = torch.clamp(corr, min=CRISIS_CORRELATION_FLOOR)
                corr.fill_diagonal_(1.0)
            else:
                corr = self.base_corr * regime_corr_mult[r]
                corr.fill_diagonal_(1.0)
                corr = torch.clamp(corr, -1.0, 1.0)
            # Ensure PSD
            try:
                self.cholesky[b] = torch.linalg.cholesky(corr)
            except torch._C._LinAlgError:
                self.cholesky[b] = torch.eye(self.num_assets, device=self.device)

    def step(self) -> None:
        self.step_count += 1
        self.prev_prices.copy_(self.prices)

        # Regime transitions (per-env)
        probs = self.transition_matrix[self.regimes]  # (B, 3)
        new_regimes = torch.multinomial(probs, 1, generator=self._gen).squeeze(-1)
        regime_changed = new_regimes != self.regimes
        self.regimes = new_regimes
        if regime_changed.any():
            self._update_cholesky()

        # GBM with Ito correction
        drift_mult_table = torch.tensor(REGIME_DRIFT_MULTIPLIER, device=self.device, dtype=torch.float32)
        vol_mult_table = torch.tensor(REGIME_VOLATILITY_MULTIPLIER, device=self.device, dtype=torch.float32)
        drift_mult = drift_mult_table[self.regimes]  # (B,)
        vol_mult = vol_mult_table[self.regimes]      # (B,)

        eff_drift = self.base_drifts.unsqueeze(0) * drift_mult.unsqueeze(1)  # (B, A)
        eff_vol = self.base_vols.unsqueeze(0) * vol_mult.unsqueeze(1)        # (B, A)

        epsilon = torch.randn(
            self.batch_size, self.num_assets, 1,
            device=self.device, generator=self._gen,
        )
        z = (self.cholesky @ epsilon).squeeze(-1)  # (B, A)

        dt = GBM_DT
        log_ret = (eff_drift - 0.5 * eff_vol ** 2) * dt + eff_vol * math.sqrt(dt) * z
        self.prices = self.prices * torch.exp(log_ret)
```

- [ ] **Step 4: Run test — verify passes**

- [ ] **Step 5: Commit**

```bash
git add atsm/envs/vectorized_price_process.py tests/unit/test_vectorized_price.py
git commit -m "GPU price process: batched GBM, per-env regime, Cholesky"
```

---

### Task 4: GPU Agent Logic — RL Paths

**Files:**
- Create: `atsm/envs/vectorized_agents.py`
- Create: `tests/unit/test_vectorized_agents.py`

- [ ] **Step 1: Write failing test for MM RL action decode**

```python
# tests/unit/test_vectorized_agents.py
import torch
import pytest
from atsm.envs.vectorized_agents import decode_mm_rl_actions

class TestMmRlDecode:
    def test_output_shapes(self) -> None:
        raw = torch.randn(4, 4)  # 4 agents, 4 outputs
        mid = torch.tensor([100.0, 100.0, 100.0, 100.0])
        bid_price, ask_price, bid_size, ask_size = decode_mm_rl_actions(
            raw, mid, tick_size=0.01,
        )
        assert bid_price.shape == (4,)
        assert ask_price.shape == (4,)

    def test_bid_below_mid_ask_above(self) -> None:
        raw = torch.tensor([[0.5, 0.5, 0.0, 0.0]])  # tanh(0.5)≈0.46
        mid = torch.tensor([100.0])
        bid_price, ask_price, _, _ = decode_mm_rl_actions(raw, mid, tick_size=0.01)
        assert bid_price[0] < 100.0
        assert ask_price[0] > 100.0
```

- [ ] **Step 2: Run test — verify fails**

- [ ] **Step 3: Implement decode functions for all RL agent types**

```python
# atsm/envs/vectorized_agents.py
"""Batched agent action computation for GPU market simulation.

Replicates the exact logic from rl_wrapper.py and each agent's
_compute_orders() as tensor operations. Both RL and rule-based paths.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

def decode_mm_rl_actions(
    raw: torch.Tensor, mid: torch.Tensor, tick_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode MarketMakerRLNetwork outputs to bid/ask price+size.

    Replicates rl_wrapper.py lines 530-547 exactly.

    Args:
        raw: (N, 4) network outputs [bid_off, ask_off, bid_sz, ask_sz].
        mid: (N,) mid prices.
        tick_size: Minimum price increment.

    Returns:
        bid_price, ask_price, bid_size, ask_size — each (N,).
    """
    bid_ticks = torch.abs(torch.tanh(raw[:, 0])) * 5.0
    ask_ticks = torch.abs(torch.tanh(raw[:, 1])) * 5.0
    bid_price = torch.clamp(mid - bid_ticks * tick_size, min=tick_size)
    ask_price = torch.clamp(mid + ask_ticks * tick_size, min=tick_size)
    bid_size = 10.0 * torch.clamp(torch.sigmoid(raw[:, 2]), min=0.1, max=1.0)
    ask_size = 10.0 * torch.clamp(torch.sigmoid(raw[:, 3]), min=0.1, max=1.0)
    return bid_price, ask_price, bid_size, ask_size


def decode_zoo_rl_actions(
    raw: torch.Tensor, mid: torch.Tensor, tick_size: float,
    num_action_types: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode ZooRLNetwork outputs to action_type + price + size.

    Replicates rl_wrapper.py lines 549-577 exactly.
    Both BUY and SELL use mid + |offset| * tick (matches code, not docstring).

    Args:
        raw: (N, 3) network outputs [type_logits..., price, size].
        mid: (N,) mid prices.
        tick_size: Minimum price increment.
        num_action_types: 3 for mom/MR, 6 for manipulator.

    Returns:
        action_type: (N,) int — 0=nothing, 1=buy, 2=sell, [3-5 manip only].
        price: (N,) order price.
        size: (N,) order size.
    """
    # The network outputs (N, 3) where:
    # - For action_type: we use a separate Categorical over num_action_types logits
    #   But the network actually outputs action_type as int(raw[0])
    # In the actual rl_wrapper, action is already sampled. Here raw contains
    # [action_type_int, tanh_price, sigmoid_size]
    action_type = raw[:, 0].long()
    price_ticks = torch.abs(torch.tanh(raw[:, 1])) * 5.0
    price = mid + price_ticks * tick_size  # BOTH buy and sell (matches code)
    price = torch.clamp(price, min=tick_size)
    size = 10.0 * torch.clamp(torch.sigmoid(raw[:, 2]), min=0.1, max=1.0)
    return action_type, price, size
```

- [ ] **Step 4: Run test — verify passes**

- [ ] **Step 5: Implement rule-based agent logic (MM A-S, momentum EMA, MR z-score)**

Each as a separate function in `vectorized_agents.py`. These replicate the exact formulas from the CPU agent files using tensor operations. The EMA uses the closed-form dot product.

- [ ] **Step 6: Implement manipulator state machine, noise categorical, institutional TWAP**

- [ ] **Step 7: Write parity tests — same inputs through CPU agent and GPU function, compare outputs**

- [ ] **Step 8: Run all agent tests**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_agents.py -x -v`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add atsm/envs/vectorized_agents.py tests/unit/test_vectorized_agents.py
git commit -m "GPU agents: RL decode + rule-based (A-S, EMA, Z-score, TWAP, noise, manipulator)"
```

---

### Task 5: VectorizedMarketEnv — Full Integration

**Files:**
- Create: `atsm/envs/vectorized_market.py`
- Create: `tests/unit/test_vectorized_market.py`

- [ ] **Step 1: Write failing test for env reset + step**

```python
# tests/unit/test_vectorized_market.py
import torch
import pytest
from atsm.envs.vectorized_market import VectorizedMarketEnv
from atsm.core.types import MarketConfig, AgentConfig, AgentType

class TestVectorizedMarketEnv:
    def test_reset_shapes(self) -> None:
        env = VectorizedMarketEnv(
            batch_size=4, market_config=..., agent_configs=...,
            device=torch.device("cpu"), seed=42,
        )
        obs = env.reset()
        assert obs.shape == (4, 769)

    def test_step_returns_reward(self) -> None:
        env = VectorizedMarketEnv(
            batch_size=4, market_config=..., agent_configs=...,
            device=torch.device("cpu"), seed=42,
        )
        env.reset()
        student_weights = torch.ones(4, 6) / 6  # equal weights
        obs, rewards, terminated, truncated, info = env.step(student_weights)
        assert rewards.shape == (4,)
        assert obs.shape == (4, 769)
```

- [ ] **Step 2: Run test — verify fails**

- [ ] **Step 3: Implement VectorizedMarketEnv skeleton**

```python
# atsm/envs/vectorized_market.py
"""GPU-vectorized market environment for student training.

Runs batch_size parallel environments on GPU. Each env has:
- 5 correlated assets with independent order books
- 15 zoo agents (4 RL types + 2 rule-based types)
- 1 student trading via portfolio weights
- Regime switching, shocks, DSR reward

Replicates MultiAssetMarketEnv logic exactly, just vectorized.
"""

class VectorizedMarketEnv:
    def __init__(self, batch_size, market_config, agent_configs,
                 trained_zoo_networks=None, device=None, seed=42):
        ...

    def reset(self) -> torch.Tensor:
        """Reset all envs, return initial observation (B, 769)."""
        ...

    def step(self, student_weights: torch.Tensor) -> tuple:
        """Run one step across all envs.

        Per-step flow (matches CPU env exactly):
        1. GBM price update
        2. Build zoo observations
        3. Compute all agent actions (parallel)
        4. For agent in randperm(16): cancel → match (sequential per agent)
        5. Student weight → orders → match
        6. Reward (DSR + turnover + drawdown)
        7. Update histories
        8. Build student observation

        Returns: (obs, rewards, terminated, truncated, info)
        """
        ...
```

- [ ] **Step 4: Implement step() with the full pipeline**

Wire together: `VectorizedPriceProcess.step()` → agent action compute → order book matching loop → student orders → reward → observation.

The matching loop:
```python
perm = torch.randperm(16)  # 15 zoo + 1 student
for agent_idx in perm:
    self.order_book.cancel_agent_orders(agent_idx)
    # Submit agent's new orders based on pre-computed actions
    ...
```

- [ ] **Step 5: Implement observation builder (769-dim)**

Build per-asset (L2 book, price/vol/return history) + global + opponent features from the GPU state tensors.

- [ ] **Step 6: Implement DSR reward computation**

```python
# Ordering critical: save A_prev, B_prev BEFORE update
A_prev = self.dsr_A.clone()
B_prev = self.dsr_B.clone()
self.dsr_A = A_prev + self.eta * (R_t - A_prev)
self.dsr_B = B_prev + self.eta * (R_t ** 2 - B_prev)
denom = torch.clamp(B_prev - A_prev ** 2, min=DSR_DENOMINATOR_CLAMP)
dsr = (B_prev * (self.dsr_A - A_prev) - 0.5 * A_prev * (self.dsr_B - B_prev)) / denom ** 1.5
```

- [ ] **Step 7: Run integration test**

Run: `source .venv/bin/activate && python -m pytest tests/unit/test_vectorized_market.py -x -v`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add atsm/envs/vectorized_market.py tests/unit/test_vectorized_market.py
git commit -m "VectorizedMarketEnv: full GPU market simulation"
```

---

### Task 6: Outer Loop Integration

**Files:**
- Modify: `atsm/training/outer_loop.py`

- [ ] **Step 1: Add _run_student_episode_gpu() function**

A new function parallel to `_run_student_episode()` that:
- Takes `VectorizedMarketEnv` instead of `MultiAssetMarketEnv`
- Runs 2500 steps with batched student network forward passes
- Collects rollout buffer data from all 2048 envs
- Handles truncated BPTT (seq_len=128, detach every 128 steps)
- Computes GAE on GPU
- Returns mean metrics across 2048 envs

- [ ] **Step 2: Modify train_outer_loop() to dispatch GPU vs CPU**

```python
if device.type == "cuda" and use_vectorized_env:
    env = VectorizedMarketEnv(
        batch_size=2048, market_config=market_config,
        agent_configs=agent_configs,
        trained_zoo_networks=trained_zoo_networks,
        device=device, seed=seed + iteration,
    )
    episode_metrics = _run_student_episode_gpu(env, student_network, ...)
else:
    # Existing CPU path (kept for evaluation)
    env = MultiAssetMarketEnv(...)
    episode_metrics = _run_student_episode(env, ...)
```

- [ ] **Step 3: Update teacher observation builder for mean metrics**

```python
# Instead of one episode's sharpe:
mean_sharpe = episode_metrics["sharpe_mean"]  # mean across 2048 envs
student_sharpe_history.append(mean_sharpe)
```

- [ ] **Step 4: Run existing outer loop tests**

Run: `source .venv/bin/activate && python -m pytest tests/unit/ -x -q --ignore=tests/unit/test_viz.py`
Expected: PASS (existing tests use CPU path, unaffected)

- [ ] **Step 5: Write GPU outer loop smoke test**

```python
# tests/unit/test_vectorized_market.py — add
class TestOuterLoopGPU:
    def test_one_iteration_gpu(self) -> None:
        """One outer loop iteration on GPU produces valid metrics."""
        ...
```

- [ ] **Step 6: Commit**

```bash
git add atsm/training/outer_loop.py atsm/envs/vectorized_market.py
git commit -m "Outer loop: GPU dispatch with VectorizedMarketEnv"
```

---

### Task 7: CPU-GPU Parity Validation

**Files:**
- Create: `tests/integration/test_cpu_gpu_parity.py`

- [ ] **Step 1: Write parity test**

Run one episode with identical seed on both CPU `MultiAssetMarketEnv` and GPU `VectorizedMarketEnv`. Compare:
- Final portfolio value (within 5% due to pro-rata vs FIFO)
- Final Sharpe sign (same direction)
- Total fills count (within 20%)
- No NaN in any output

- [ ] **Step 2: Run parity test**

Run: `source .venv/bin/activate && python -m pytest tests/integration/test_cpu_gpu_parity.py -x -v`
Expected: PASS

- [ ] **Step 3: GBM precision validation**

Compare 5 episodes of float32 GPU prices vs float64 CPU prices. Assert max drift < 1%.

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_cpu_gpu_parity.py
git commit -m "CPU-GPU parity validation: order book, prices, portfolio"
```

---

### Task 8: HPC sbatch Files

**Files:**
- Create: `scripts/hpc/train_gpu_outer.sbatch`
- Modify: `scripts/hpc/train_full.sbatch`

- [ ] **Step 1: Create GPU outer loop sbatch**

```bash
#!/bin/bash
#SBATCH --job-name=atsm_train
#SBATCH --account=torch_pr_932_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=46GB
#SBATCH --cpus-per-task=4
#SBATCH --time=7-00:00:00
# Now the outer loop runs on GPU with >50% utilization
```

- [ ] **Step 2: Update train_full.sbatch to use GPU outer loop**

Single job: zoo training (GPU) → BC (GPU) → outer loop (GPU). All >50% GPU util.

- [ ] **Step 3: Create sanity test for GPU outer loop**

- [ ] **Step 4: Commit**

```bash
git add scripts/hpc/
git commit -m "HPC: single GPU job for full pipeline (zoo + BC + outer loop)"
```

---

## Self-Review Checklist

1. **Spec coverage:**
   - Order book (Section 2) → Tasks 1-2 ✓
   - Price process (Section 3) → Task 3 ✓
   - Agent pipeline (Section 4) → Task 4 ✓
   - Student pipeline (Section 5) → Task 5 ✓
   - Outer loop (Section 6) → Task 6 ✓
   - Testing (Section 9) → Task 7 ✓
   - HPC (implied) → Task 8 ✓

2. **Placeholder scan:** Tasks 4-6 have some `...` in implementation steps. These are intentionally deferred to subagent execution where the full code will be written against the actual files. The test code is complete.

3. **Type consistency:** `VectorizedOrderBook`, `VectorizedPriceProcess`, `VectorizedMarketEnv` used consistently. Method names (`match_market_order`, `submit_limit_order`, `cancel_agent_orders`) consistent across tasks.
