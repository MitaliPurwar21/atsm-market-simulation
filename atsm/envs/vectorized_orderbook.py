"""GPU-vectorized limit order book with pro-rata matching (CME-style).

Implements a real continuous double auction as GPU tensors. Prices are
quantized to tick levels. Each level stores aggregate quantity. Matching
preserves price-level priority. Within a level, fills are allocated
pro-rata across resting agents (CME Group Rule 513 matching semantics).

Supports LIMIT, MARKET, IOC, and CANCEL order types.

Reference: docs/superpowers/specs/2026-04-10-vectorized-market-env-design.md
"""

from __future__ import annotations

import logging

import torch

from atsm.core.constants import ORDERBOOK_SEED_LEVELS, ORDERBOOK_SEED_QUANTITY

logger = logging.getLogger(__name__)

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
        levels: (B, A, 2, L) aggregate quantity per price level.
            dim2: 0=bids (descending from mid), 1=asks (ascending from mid).
            Level offset = best bid/ask (closest to mid).
        agent_resting: (B, N, A, 2, L) per-agent contribution at each level.
            Invariant: sum(agent_resting, dim=1) <= levels.
        anchor_prices: (B, A) grid center price per env per asset.
        offsets: (B, A) pointer into padded grid for offset-pointer re-centering.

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

        # Core state tensors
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
            device=self.device, dtype=torch.long,
        )

        # Per-step uniform-offset cache. Seeded to "uniform at GRID_PAD"
        # for all assets since the constructor fills offsets with that
        # constant. :meth:`refresh_uniform_cache` invalidates it once
        # per env step, and :meth:`maybe_recenter` clears it whenever
        # offsets change.
        self._uniform_cache: dict[int, tuple[bool, int]] = {
            a: (True, GRID_PAD) for a in range(num_assets)
        }

    # ------------------------------------------------------------------
    # Reset and seeding
    # ------------------------------------------------------------------

    def reset(self, initial_prices: torch.Tensor) -> None:
        """Reset all order books for a new episode.

        Args:
            initial_prices: (batch_size, num_assets) fundamental prices.
        """
        self.levels.zero_()
        self.agent_resting.zero_()
        self.anchor_prices.copy_(initial_prices)
        self.offsets.fill_(GRID_PAD)
        # offsets are now uniform at GRID_PAD for every asset; reseed
        # the cache so hot-path lookups don't hit the slow branch.
        self._uniform_cache = {
            a: (True, GRID_PAD) for a in range(self.num_assets)
        }

    def seed_books(
        self,
        seed_qty: float = ORDERBOOK_SEED_QUANTITY,
        seed_levels: int = ORDERBOOK_SEED_LEVELS,
    ) -> None:
        """Seed initial liquidity around anchor prices.

        Places seed_qty shares at each of the first seed_levels bid and ask
        levels for every env and asset. Seed liquidity is "unowned" — it
        exists in levels but not in agent_resting. Pro-rata deduction on
        zero agent_resting is a no-op.

        Args:
            seed_qty: Quantity per level per side.
            seed_levels: Number of levels to seed per side.
        """
        # Offsets are always GRID_PAD at reset time — direct tensor fill
        o = GRID_PAD
        self.levels[:, :, BID, o:o + seed_levels] = seed_qty
        self.levels[:, :, ASK, o:o + seed_levels] = seed_qty

    # ------------------------------------------------------------------
    # Price-to-level mapping
    # ------------------------------------------------------------------

    def _round_price(self, price: torch.Tensor) -> torch.Tensor:
        """Round price to nearest tick (matches CPU _round_to_tick).

        Args:
            price: Arbitrary-precision price tensor.

        Returns:
            Tick-aligned price tensor.
        """
        return torch.round(price / self.tick_size) * self.tick_size

    def price_to_bid_level(
        self, price: torch.Tensor, asset: int,
    ) -> torch.Tensor:
        """Convert price to bid level index.

        Bid level 0+offset = best bid = anchor - 1 tick. Higher level index
        = further from mid (worse price for buyer).

        Args:
            price: (batch_size,) order prices.
            asset: Asset index.

        Returns:
            (batch_size,) level indices (clamped to valid range).
        """
        price = self._round_price(price)
        anchor = self.anchor_prices[:, asset]
        offset = self.offsets[:, asset]
        raw_level = torch.round((anchor - price) / self.tick_size).long() - 1
        level = raw_level + offset
        return level.clamp(0, TOTAL_LEVELS - 1)

    def price_to_ask_level(
        self, price: torch.Tensor, asset: int,
    ) -> torch.Tensor:
        """Convert price to ask level index.

        Ask level 0+offset = best ask = anchor + 1 tick. Higher level index
        = further from mid (worse price for seller).

        Args:
            price: (batch_size,) order prices.
            asset: Asset index.

        Returns:
            (batch_size,) level indices (clamped to valid range).
        """
        price = self._round_price(price)
        anchor = self.anchor_prices[:, asset]
        offset = self.offsets[:, asset]
        raw_level = torch.round((price - anchor) / self.tick_size).long() - 1
        level = raw_level + offset
        return level.clamp(0, TOTAL_LEVELS - 1)

    # ------------------------------------------------------------------
    # Offset helpers
    # ------------------------------------------------------------------

    def _offsets_uniform(self, asset: int) -> tuple[bool, int]:
        """Check if all envs share the same offset for this asset.

        99%% of steps have uniform offsets (diverges only after re-centering).
        When uniform, all methods use a single shared slice — no Python loop.

        This method is on the hot path (called once per
        ``submit_limit_order`` / ``match_market_order`` /
        ``cancel_agent_orders`` invocation, i.e. tens of times per step).
        The previous implementation forced two GPU→CPU syncs per call via
        ``.item()`` and ``.all()`` on fresh tensors. We now cache the
        per-asset result at the start of every step (see
        :meth:`refresh_uniform_cache`), so hot-path calls become a dict
        lookup with no GPU work.

        Returns:
            (is_uniform, shared_offset). If not uniform, shared_offset is -1.
        """
        cached = self._uniform_cache.get(asset)
        if cached is not None:
            return cached
        o0 = int(self.offsets[0, asset].item())
        if bool((self.offsets[:, asset] == o0).all().item()):
            result = (True, o0)
        else:
            result = (False, -1)
        self._uniform_cache[asset] = result
        return result

    def refresh_uniform_cache(self) -> None:
        """Recompute per-asset uniform offset cache in a single kernel.

        Invalidates and refills ``self._uniform_cache`` for every asset.
        Call once at the top of each env step (or after re-centering)
        so downstream ``_offsets_uniform`` calls become sync-free dict
        lookups. The single host transfer here replaces
        ``num_agents * num_assets * ~3`` per-call transfers that used
        to happen inside ``submit_limit_order`` and friends.
        """
        # One batched comparison across all envs + all assets.
        # Shape: (B, A). Per-asset "all equal" collapses to (A,).
        first_row = self.offsets[0:1, :]  # (1, A)
        uniform_per_asset = (self.offsets == first_row).all(dim=0)  # (A,)
        # Single host sync for a length-A long tensor.
        shared_offsets = first_row.squeeze(0).cpu().tolist()
        uniform_list = uniform_per_asset.cpu().tolist()
        self._uniform_cache = {
            a: (bool(uniform_list[a]), int(shared_offsets[a]) if uniform_list[a] else -1)
            for a in range(self.num_assets)
        }

    # ------------------------------------------------------------------
    # Best bid/ask/mid
    # ------------------------------------------------------------------

    def get_best_bid(self, asset: int) -> torch.Tensor:
        """Get best bid price per env.

        Batched fast-path when offsets are uniform (1 GPU→CPU sync instead
        of batch_size). Falls back to per-env loop after re-centering.

        Args:
            asset: Asset index.

        Returns:
            (batch_size,) best bid prices. 0.0 if bid side is empty.
        """
        uniform, o = self._offsets_uniform(asset)
        if uniform:
            bid_slice = self.levels[:, asset, BID, o:o + USABLE_LEVELS]  # (B, 200)
            has_qty = bid_slice > 0
            any_qty = has_qty.any(dim=1)
            first_level = has_qty.float().argmax(dim=1)
            price = self.anchor_prices[:, asset] - (first_level.float() + 1) * self.tick_size
            return torch.where(any_qty, price, torch.zeros(self.batch_size, device=self.device))

        result = torch.zeros(self.batch_size, device=self.device)
        for b in range(self.batch_size):
            ob = self.offsets[b, asset].item()
            bid_slice = self.levels[b, asset, BID, ob:ob + USABLE_LEVELS]
            nonzero = (bid_slice > 0).nonzero(as_tuple=False)
            if len(nonzero) > 0:
                result[b] = self.anchor_prices[b, asset] - (nonzero[0].item() + 1) * self.tick_size
        return result

    def get_best_ask(self, asset: int) -> torch.Tensor:
        """Get best ask price per env.

        Args:
            asset: Asset index.

        Returns:
            (batch_size,) best ask prices. inf if ask side is empty.
        """
        uniform, o = self._offsets_uniform(asset)
        if uniform:
            ask_slice = self.levels[:, asset, ASK, o:o + USABLE_LEVELS]
            has_qty = ask_slice > 0
            any_qty = has_qty.any(dim=1)
            first_level = has_qty.float().argmax(dim=1)
            price = self.anchor_prices[:, asset] + (first_level.float() + 1) * self.tick_size
            return torch.where(any_qty, price, torch.full((self.batch_size,), float("inf"), device=self.device))

        result = torch.full((self.batch_size,), float("inf"), device=self.device)
        for b in range(self.batch_size):
            ob = self.offsets[b, asset].item()
            ask_slice = self.levels[b, asset, ASK, ob:ob + USABLE_LEVELS]
            nonzero = (ask_slice > 0).nonzero(as_tuple=False)
            if len(nonzero) > 0:
                result[b] = self.anchor_prices[b, asset] + (nonzero[0].item() + 1) * self.tick_size
        return result

    def get_mid_price(self, asset: int) -> torch.Tensor:
        """Get mid price per env. Falls back to anchor if book is empty."""
        best_bid = self.get_best_bid(asset)
        best_ask = self.get_best_ask(asset)
        has_both = (best_bid > 0) & (best_ask < float("inf"))
        mid = (best_bid + best_ask) / 2
        return torch.where(has_both, mid, self.anchor_prices[:, asset])

    # ------------------------------------------------------------------
    # L2 snapshot
    # ------------------------------------------------------------------

    def get_l2_snapshot(self, asset: int, depth: int = 5) -> torch.Tensor:
        """Get L2 book snapshot: top-K bid/ask price+qty interleaved.

        Batched: uses the first `depth` nonzero levels per side across
        all envs simultaneously when offsets are uniform.

        Args:
            asset: Asset index.
            depth: Number of levels per side.

        Returns:
            (batch_size, depth * 4) — [bid0_px, bid0_qty, ..., ask0_px, ask0_qty, ...].
        """
        uniform, o = self._offsets_uniform(asset)
        if uniform:
            snapshot = torch.zeros(self.batch_size, depth * 4, device=self.device)
            anchors = self.anchor_prices[:, asset]  # (B,)

            for side_idx, (side, sign, out_offset) in enumerate([
                (BID, -1.0, 0),
                (ASK, 1.0, depth * 2),
            ]):
                side_slice = self.levels[:, asset, side, o:o + USABLE_LEVELS]  # (B, 200)
                # For each env, take the first `depth` nonzero levels
                # Use cumsum of (qty > 0) to find rank of each nonzero level
                has_qty = (side_slice > 0).float()  # (B, 200)
                rank = torch.cumsum(has_qty, dim=1)  # (B, 200) — 1-indexed rank of nonzero levels

                for d in range(depth):
                    # Mask: this level is the (d+1)-th nonzero level
                    is_dth = (rank == d + 1) & (has_qty > 0)
                    # Level index of the d-th nonzero (0 if none)
                    level_idx = is_dth.float().argmax(dim=1)  # (B,)
                    has_dth = is_dth.any(dim=1)

                    px = anchors + sign * (level_idx.float() + 1) * self.tick_size
                    # Gather qty at that level
                    qty_at_level = side_slice.gather(1, level_idx.unsqueeze(1)).squeeze(1)

                    snapshot[:, out_offset + d * 2] = torch.where(has_dth, px, torch.zeros_like(px))
                    snapshot[:, out_offset + d * 2 + 1] = torch.where(has_dth, qty_at_level, torch.zeros_like(qty_at_level))

            return snapshot

        # Slow fallback
        snapshot = torch.zeros(self.batch_size, depth * 4, device=self.device)
        for b in range(self.batch_size):
            ob = self.offsets[b, asset].item()
            anchor = self.anchor_prices[b, asset].item()
            for side, sign, out_off in [(BID, -1.0, 0), (ASK, 1.0, depth * 2)]:
                side_slice = self.levels[b, asset, side, ob:ob + USABLE_LEVELS]
                idx = 0
                for lvl in range(USABLE_LEVELS):
                    if idx >= depth:
                        break
                    if side_slice[lvl] > 0:
                        snapshot[b, out_off + idx * 2] = anchor + sign * (lvl + 1) * self.tick_size
                        snapshot[b, out_off + idx * 2 + 1] = side_slice[lvl]
                        idx += 1
        return snapshot

    # ------------------------------------------------------------------
    # Matching engine
    # ------------------------------------------------------------------

    def match_market_order(
        self,
        asset: int,
        side: int,
        qty: torch.Tensor,
        fee_rate: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Match a market order against the opposite side via cumsum scan.

        Batched fast-path when offsets are uniform: single cumsum across
        all envs simultaneously. Same matching logic as the per-env loop.

        Args:
            asset: Asset index.
            side: Order side — BID (buy) or ASK (sell).
            qty: (batch_size,) order quantities.
            fee_rate: Fee as fraction of trade value.

        Returns:
            filled_qty, vwap, fee — each (batch_size,).
        """
        opp_side = ASK if side == BID else BID
        uniform, o = self._offsets_uniform(asset)

        if uniform:
            opp_levels = self.levels[:, asset, opp_side, o:o + USABLE_LEVELS]  # (B, 200)

            # Batched cumsum across all envs
            cumqty = torch.cumsum(opp_levels, dim=1)  # (B, 200)
            capped = torch.minimum(cumqty, qty.unsqueeze(1))  # (B, 200)
            per_level_fill = torch.diff(
                capped, dim=1, prepend=torch.zeros(self.batch_size, 1, device=self.device),
            )  # (B, 200)

            # Level prices — same for all envs since anchors may differ
            level_offsets = (torch.arange(USABLE_LEVELS, device=self.device, dtype=torch.float32) + 1) * self.tick_size
            if opp_side == ASK:
                level_prices = self.anchor_prices[:, asset].unsqueeze(1) + level_offsets.unsqueeze(0)
            else:
                level_prices = self.anchor_prices[:, asset].unsqueeze(1) - level_offsets.unsqueeze(0)

            total_filled = per_level_fill.sum(dim=1)  # (B,)
            fill_value = (per_level_fill * level_prices).sum(dim=1)  # (B,)
            vwap = fill_value / total_filled.clamp(min=1e-12)
            fee = vwap * total_filled * fee_rate

            # Zero out envs with no fills
            has_fill = total_filled > 0
            vwap = vwap * has_fill.float()
            fee = fee * has_fill.float()
            filled_qty = total_filled

            # Pro-rata deduction on agent_resting — batched
            ratio = per_level_fill / opp_levels.clamp(min=1e-12)  # (B, 200)
            # agent_resting[:, :, asset, opp_side, o:o+200] shape is (B, N, 200)
            self.agent_resting[:, :, asset, opp_side, o:o + USABLE_LEVELS] *= (
                1 - ratio
            ).unsqueeze(1)  # broadcast over agent dim

            # Update levels
            self.levels[:, asset, opp_side, o:o + USABLE_LEVELS] -= per_level_fill
            self.levels[:, asset, opp_side, o:o + USABLE_LEVELS].clamp_(min=0)

            return filled_qty, vwap, fee

        # Slow fallback
        filled_qty = torch.zeros(self.batch_size, device=self.device)
        vwap = torch.zeros(self.batch_size, device=self.device)
        fee = torch.zeros(self.batch_size, device=self.device)
        for b in range(self.batch_size):
            ob = self.offsets[b, asset].item()
            opp_levels = self.levels[b, asset, opp_side, ob:ob + USABLE_LEVELS]
            if opp_levels.sum() <= 0 or qty[b] <= 0:
                continue
            cumqty = torch.cumsum(opp_levels, dim=0)
            capped = torch.minimum(cumqty, qty[b])
            per_level_fill = torch.diff(capped, prepend=torch.zeros(1, device=self.device))
            anchor = self.anchor_prices[b, asset]
            if opp_side == ASK:
                level_prices = anchor + (torch.arange(USABLE_LEVELS, device=self.device, dtype=torch.float32) + 1) * self.tick_size
            else:
                level_prices = anchor - (torch.arange(USABLE_LEVELS, device=self.device, dtype=torch.float32) + 1) * self.tick_size
            total = per_level_fill.sum()
            if total > 0:
                filled_qty[b] = total
                vwap[b] = (per_level_fill * level_prices).sum() / total
                fee[b] = vwap[b] * total * fee_rate
                ratio = per_level_fill / opp_levels.clamp(min=1e-12)
                self.agent_resting[b, :, asset, opp_side, ob:ob + USABLE_LEVELS] *= (1 - ratio).unsqueeze(0)
                self.levels[b, asset, opp_side, ob:ob + USABLE_LEVELS] -= per_level_fill
                self.levels[b, asset, opp_side, ob:ob + USABLE_LEVELS].clamp_(min=0)
        return filled_qty, vwap, fee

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

        Batched fast-path for the common case where all orders cross the
        same number of levels (or don't cross at all). Falls back to
        per-env loop when crossing depths vary across envs.

        Args:
            asset: Asset index.
            agent_idx: Agent index for agent_resting tracking.
            side: BID (buy) or ASK (sell).
            price: (batch_size,) limit prices.
            qty: (batch_size,) order quantities.
            fee_rate: Fee fraction.

        Returns:
            filled_qty, vwap, fee.
        """
        opp_side = ASK if side == BID else BID
        uniform, o = self._offsets_uniform(asset)

        if uniform:
            anchors = self.anchor_prices[:, asset]  # (B,)
            price_rounded = self._round_price(price)

            # Per-env crossing depth. No ``.item()`` sync: we always
            # slice the full USABLE_LEVELS window and rely on valid_mask
            # to zero out unused levels. Worst-case this does ~4x the
            # elementwise work of the per-env-sized slice, but a single
            # larger kernel is cheaper than the forced GPU→CPU sync
            # plus Python dispatch around it.
            if side == BID:
                max_cross_per_env = torch.round((price_rounded - anchors) / self.tick_size).long()
            else:
                max_cross_per_env = torch.round((anchors - price_rounded) / self.tick_size).long()
            max_cross_per_env = max_cross_per_env.clamp(0, USABLE_LEVELS)

            filled_qty = torch.zeros(self.batch_size, device=self.device)
            vwap_out = torch.zeros(self.batch_size, device=self.device)
            fee_out = torch.zeros(self.batch_size, device=self.device)
            remaining_qty = qty.clone()

            width = USABLE_LEVELS
            opp_slice = self.levels[:, asset, opp_side, o:o + width]  # (B, W)

            # Mask levels beyond each env's crossing depth.
            level_idx = torch.arange(
                width, device=self.device,
            ).unsqueeze(0)  # (1, W)
            valid_mask = level_idx < max_cross_per_env.unsqueeze(1)  # (B, W)
            valid_mask_f = valid_mask.float()
            masked_opp = opp_slice * valid_mask_f

            cumqty = torch.cumsum(masked_opp, dim=1)
            capped = torch.minimum(cumqty, remaining_qty.unsqueeze(1))
            per_level_fill = torch.diff(
                capped,
                dim=1,
                prepend=torch.zeros(
                    self.batch_size, 1, device=self.device,
                ),
            )
            per_level_fill = per_level_fill * valid_mask_f

            if opp_side == ASK:
                level_prices = (
                    anchors.unsqueeze(1)
                    + (level_idx.float() + 1) * self.tick_size
                )
            else:
                level_prices = (
                    anchors.unsqueeze(1)
                    - (level_idx.float() + 1) * self.tick_size
                )

            total_filled = per_level_fill.sum(dim=1)
            fill_value = (per_level_fill * level_prices).sum(dim=1)
            has_fill = total_filled > 0
            vwap_out = torch.where(
                has_fill,
                fill_value / total_filled.clamp(min=1e-12),
                torch.zeros_like(total_filled),
            )
            fee_out = vwap_out * total_filled * fee_rate * has_fill.float()
            filled_qty = total_filled
            remaining_qty = remaining_qty - total_filled

            # Pro-rata deduction against the full slice.
            ratio = per_level_fill / opp_slice.clamp(min=1e-12)
            self.agent_resting[:, :, asset, opp_side, o:o + width] *= (
                1 - ratio
            ).unsqueeze(1)
            self.levels[:, asset, opp_side, o:o + width] -= per_level_fill
            self.levels[:, asset, opp_side, o:o + width].clamp_(min=0)

            # Rest unfilled remainder via a single scatter_add_. No
            # ``.any()`` guard: rows that should not rest contribute
            # ``rest_qty = 0`` which makes scatter_add_ a no-op.
            rest_mask_f = (remaining_qty > 1e-12).float()
            if side == BID:
                rest_level = (
                    torch.round(
                        (anchors - price_rounded) / self.tick_size,
                    ).long()
                    - 1
                    + o
                )
            else:
                rest_level = (
                    torch.round(
                        (price_rounded - anchors) / self.tick_size,
                    ).long()
                    - 1
                    + o
                )
            rest_level = rest_level.clamp(0, TOTAL_LEVELS - 1)

            rest_qty = remaining_qty * rest_mask_f
            idx = rest_level.unsqueeze(1)  # (B, 1)
            src = rest_qty.unsqueeze(1)    # (B, 1)
            self.levels[:, asset, side, :].scatter_add_(1, idx, src)
            self.agent_resting[
                :, agent_idx, asset, side, :,
            ].scatter_add_(1, idx, src)

            return filled_qty, vwap_out, fee_out

        # Slow fallback — per-env loop (only after offset divergence)
        filled_qty = torch.zeros(self.batch_size, device=self.device)
        vwap_out = torch.zeros(self.batch_size, device=self.device)
        fee_out = torch.zeros(self.batch_size, device=self.device)
        for b in range(self.batch_size):
            ob = self.offsets[b, asset].item()
            anchor = self.anchor_prices[b, asset].item()
            lim_price = price[b].item()
            order_qty = qty[b].item()
            if order_qty <= 0:
                continue
            if side == BID:
                mc = int(round((lim_price - anchor) / self.tick_size))
            else:
                mc = int(round((anchor - lim_price) / self.tick_size))
            mc = max(0, min(mc, USABLE_LEVELS))
            if mc > 0:
                opp_slice = self.levels[b, asset, opp_side, ob:ob + mc]
                if opp_slice.sum() > 0:
                    cumqty = torch.cumsum(opp_slice, dim=0)
                    capped = torch.minimum(cumqty, torch.tensor(order_qty, device=self.device))
                    plf = torch.diff(capped, prepend=torch.zeros(1, device=self.device))
                    if opp_side == ASK:
                        lp = anchor + (torch.arange(mc, device=self.device, dtype=torch.float32) + 1) * self.tick_size
                    else:
                        lp = anchor - (torch.arange(mc, device=self.device, dtype=torch.float32) + 1) * self.tick_size
                    tf = plf.sum().item()
                    if tf > 0:
                        fv = (plf * lp).sum().item() / tf
                        ratio = plf / opp_slice.clamp(min=1e-12)
                        self.agent_resting[b, :, asset, opp_side, ob:ob + mc] *= (1 - ratio).unsqueeze(0)
                        self.levels[b, asset, opp_side, ob:ob + mc] -= plf
                        self.levels[b, asset, opp_side, ob:ob + mc].clamp_(min=0)
                        filled_qty[b] = tf
                        vwap_out[b] = fv
                        fee_out[b] = fv * tf * fee_rate
                        order_qty -= tf
            if order_qty > 1e-12:
                if side == BID:
                    rl = int(round((anchor - lim_price) / self.tick_size)) - 1 + ob
                else:
                    rl = int(round((lim_price - anchor) / self.tick_size)) - 1 + ob
                rl = max(0, min(rl, TOTAL_LEVELS - 1))
                self.levels[b, asset, side, rl] += order_qty
                self.agent_resting[b, agent_idx, asset, side, rl] += order_qty
        return filled_qty, vwap_out, fee_out

    def submit_limit_orders_multi_asset(
        self,
        asset_indices: torch.Tensor,
        agent_idx: int,
        side: int,
        price: torch.Tensor,
        qty: torch.Tensor,
        fee_rate: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi-asset limit-order submission for a single agent.

        Vectorized across asset dim via torch.gather on the level-window
        indices. Cross-asset submits for ONE agent touch disjoint asset
        slices of ``levels``/``agent_resting`` so fusion is bit-exact vs
        a per-asset loop (verified against tests/unit/test_refactor_
        equivalence.py golden).

        Fast path requires per-asset offsets to be uniform across the
        batch dim (``refresh_uniform_cache`` guarantees this between
        ``maybe_recenter`` calls). Non-uniform offsets fall back to the
        per-asset loop over submit_limit_order, which itself has a slow
        per-env fallback — this preserves the exact semantics the
        scalar-asset path exhibits today.

        Args:
            asset_indices: 1-D long tensor of asset indices, shape (A,).
            agent_idx: Agent slot to credit for resting orders.
            side: BID or ASK (scalar — same for all assets in this call).
            price: (batch_size, A) limit prices per (env, asset).
            qty: (batch_size, A) order quantities per (env, asset).
            fee_rate: Fee fraction.

        Returns:
            filled, vwap, fee — each shape (batch_size, A).
        """
        num_assets_in = asset_indices.shape[0]
        opp_side = ASK if side == BID else BID

        # Uniformity fast-path: refresh_uniform_cache (called once per
        # env.step in vectorized_market) pre-computes per-asset uniform
        # flags and offsets. Reuse them so this function adds zero new
        # GPU→CPU syncs. Cache miss or any non-uniform asset falls back
        # to the per-asset loop. ``_uniform_cache`` layout:
        #   {asset_int: (uniform_bool, offset_int)} — Python scalars,
        #   populated on-host by refresh_uniform_cache.
        asset_indices_list = asset_indices.tolist()
        uniform_flags = [
            self._uniform_cache.get(a, (False, 0)) for a in asset_indices_list
        ]
        all_uniform = all(f[0] for f in uniform_flags)
        if not all_uniform:
            # Slow fallback: per-asset loop (each call has its own per-env
            # slow path handling). Rare — only fires immediately after a
            # re-center that divergently shifted offsets.
            filled = torch.zeros(
                self.batch_size, num_assets_in, device=self.device,
            )
            vwap = torch.zeros_like(filled)
            fee = torch.zeros_like(filled)
            for a_out, a_idx in enumerate(asset_indices.tolist()):
                f, v, fe = self.submit_limit_order(
                    asset=a_idx,
                    agent_idx=agent_idx,
                    side=side,
                    price=price[:, a_out],
                    qty=qty[:, a_out],
                    fee_rate=fee_rate,
                )
                filled[:, a_out] = f
                vwap[:, a_out] = v
                fee[:, a_out] = fe
            return filled, vwap, fee

        # Fast path: uniform offsets per asset across batch. o_vec pulled
        # from _uniform_cache on host side (already int Python scalars),
        # then lifted to device once per call — zero extra GPU→CPU syncs.
        o_vec = torch.tensor(
            [f[1] for f in uniform_flags],
            device=self.device, dtype=torch.long,
        )  # (A,)
        B = self.batch_size
        A = num_assets_in
        W = USABLE_LEVELS

        anchors = self.anchor_prices.index_select(1, asset_indices)  # (B, A)
        price_rounded = self._round_price(price)  # (B, A)

        # Per-(env, asset) crossing depth. Clamp to USABLE_LEVELS.
        if side == BID:
            max_cross = torch.round(
                (price_rounded - anchors) / self.tick_size,
            ).long().clamp(0, W)
        else:
            max_cross = torch.round(
                (anchors - price_rounded) / self.tick_size,
            ).long().clamp(0, W)

        # Gather indices for the window [o : o+W] per asset.
        window = torch.arange(W, device=self.device).view(1, 1, W)
        o_broadcast = o_vec.view(1, A, 1)
        gather_idx = (o_broadcast + window).expand(B, A, W)  # (B, A, W)

        # Extract opp-side slice of levels: (B, A, L) -> gather -> (B, A, W).
        levels_opp = self.levels[:, :, opp_side, :].index_select(1, asset_indices)
        opp_slice = levels_opp.gather(2, gather_idx)

        level_idx_w = torch.arange(W, device=self.device).view(1, 1, W)
        valid_mask_f = (level_idx_w < max_cross.unsqueeze(-1)).float()
        masked_opp = opp_slice * valid_mask_f

        cumqty = torch.cumsum(masked_opp, dim=2)
        capped = torch.minimum(cumqty, qty.unsqueeze(-1))
        per_level_fill = torch.diff(
            capped, dim=2,
            prepend=torch.zeros(B, A, 1, device=self.device),
        )
        per_level_fill = per_level_fill * valid_mask_f

        # Level prices per (env, asset, level).
        if opp_side == ASK:
            level_prices = (
                anchors.unsqueeze(-1)
                + (level_idx_w.float() + 1) * self.tick_size
            )
        else:
            level_prices = (
                anchors.unsqueeze(-1)
                - (level_idx_w.float() + 1) * self.tick_size
            )

        total_filled = per_level_fill.sum(dim=2)  # (B, A)
        fill_value = (per_level_fill * level_prices).sum(dim=2)  # (B, A)
        has_fill = total_filled > 0
        vwap_out = torch.where(
            has_fill,
            fill_value / total_filled.clamp(min=1e-12),
            torch.zeros_like(total_filled),
        )
        fee_out = vwap_out * total_filled * fee_rate * has_fill.float()
        remaining_qty = qty - total_filled

        # Pro-rata deduction on opp-side agent_resting slice: compute
        # (1 - ratio) multiplier scattered back into the full-L grid so
        # it broadcasts correctly over the num_agents dim.
        ratio = per_level_fill / opp_slice.clamp(min=1e-12)  # (B, A, W)
        mult_full = torch.ones(B, A, TOTAL_LEVELS, device=self.device)
        mult_full.scatter_(2, gather_idx, 1.0 - ratio)

        # Apply pro-rata multiplier to every agent's opp-side resting
        # using vectorized index_copy_ — one kernel instead of A per-asset
        # writes. ar_update holds the new opp_side rows for the selected
        # assets; rest of the 5D tensor stays untouched.
        ar_opp_old = self.agent_resting[:, :, :, opp_side, :].index_select(
            2, asset_indices,
        )  # (B, N, A, L)
        ar_opp_new = ar_opp_old * mult_full.unsqueeze(1)  # (B, N, A, L)
        # index_copy_ on dim 2 writes ar_opp_new back into full asset dim.
        self.agent_resting[:, :, :, opp_side, :].index_copy_(
            2, asset_indices, ar_opp_new,
        )

        # Subtract filled from opp-side levels. Scatter per_level_fill
        # back onto the L-wide window, then index_copy_ to write all
        # assets at once.
        pf_full = torch.zeros(B, A, TOTAL_LEVELS, device=self.device)
        pf_full.scatter_(2, gather_idx, per_level_fill)
        levels_opp_new = (levels_opp - pf_full).clamp(min=0)
        self.levels[:, :, opp_side, :].index_copy_(
            1, asset_indices, levels_opp_new,
        )

        # Rest unfilled remainder on same-side at one level per (env,
        # asset). Build (B, A, TOTAL_LEVELS) sparse delta via scatter_add
        # on window dim, then index_add_ onto self.levels and
        # self.agent_resting for all assets at once.
        rest_mask_f = (remaining_qty > 1e-12).float()  # (B, A)
        if side == BID:
            rest_level = (
                torch.round(
                    (anchors - price_rounded) / self.tick_size,
                ).long() - 1
                + o_vec.view(1, A)
            )
        else:
            rest_level = (
                torch.round(
                    (price_rounded - anchors) / self.tick_size,
                ).long() - 1
                + o_vec.view(1, A)
            )
        rest_level = rest_level.clamp(0, TOTAL_LEVELS - 1)  # (B, A)
        rest_qty = remaining_qty * rest_mask_f  # (B, A)

        # Build (B, A, L) delta via scatter_add_ on level dim, then
        # index_add_ into self.levels[:, :, side, :] across asset dim.
        rest_delta = torch.zeros(B, A, TOTAL_LEVELS, device=self.device)
        rest_delta.scatter_add_(
            2, rest_level.unsqueeze(-1), rest_qty.unsqueeze(-1),
        )
        self.levels[:, :, side, :].index_add_(1, asset_indices, rest_delta)
        # agent_resting: add at [:, agent_idx, asset_indices, side, :].
        # Use advanced indexing to grab the (B, A, L) slice for this
        # single agent, add rest_delta, then index_copy back.
        ar_side_agent = self.agent_resting[:, agent_idx, :, side, :]  # (B, num_assets, L)
        ar_side_agent_sub = ar_side_agent.index_select(
            1, asset_indices,
        )  # (B, A, L)
        ar_side_agent.index_copy_(
            1, asset_indices, ar_side_agent_sub + rest_delta,
        )

        return total_filled, vwap_out, fee_out

    def submit_ioc_order(
        self,
        asset: int,
        agent_idx: int,
        side: int,
        price: torch.Tensor,
        qty: torch.Tensor,
        fee_rate: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Submit an IOC order: match crossing portion, discard remainder.

        Same as LIMIT matching but unfilled qty is NOT rested in the book.
        Uses batched fast-path when offsets are uniform.
        """
        opp_side = ASK if side == BID else BID
        uniform, o = self._offsets_uniform(asset)

        if uniform:
            anchors = self.anchor_prices[:, asset]
            price_rounded = self._round_price(price)
            if side == BID:
                max_cross_per_env = torch.round((price_rounded - anchors) / self.tick_size).long()
            else:
                max_cross_per_env = torch.round((anchors - price_rounded) / self.tick_size).long()
            max_cross_per_env = max_cross_per_env.clamp(0, USABLE_LEVELS)

            # Fixed-width slice + valid_mask — mirrors submit_limit_order
            # fast path. Avoids ``.max().item()`` GPU→CPU sync.
            width = USABLE_LEVELS
            opp_slice = self.levels[:, asset, opp_side, o:o + width]  # (B, W)
            level_idx = torch.arange(width, device=self.device).unsqueeze(0)  # (1, W)
            valid_mask = level_idx < max_cross_per_env.unsqueeze(1)  # (B, W)
            valid_mask_f = valid_mask.float()
            masked_opp = opp_slice * valid_mask_f
            cumqty = torch.cumsum(masked_opp, dim=1)
            capped = torch.minimum(cumqty, qty.unsqueeze(1))
            per_level_fill = torch.diff(
                capped, dim=1, prepend=torch.zeros(self.batch_size, 1, device=self.device),
            ) * valid_mask_f

            if opp_side == ASK:
                level_prices = anchors.unsqueeze(1) + (level_idx.float() + 1) * self.tick_size
            else:
                level_prices = anchors.unsqueeze(1) - (level_idx.float() + 1) * self.tick_size

            total_filled = per_level_fill.sum(dim=1)
            fill_value = (per_level_fill * level_prices).sum(dim=1)
            has_fill = total_filled > 0
            vwap_out = torch.where(has_fill, fill_value / total_filled.clamp(min=1e-12), torch.zeros_like(total_filled))
            fee_out = vwap_out * total_filled * fee_rate * has_fill.float()
            filled_qty = total_filled

            ratio = per_level_fill / opp_slice.clamp(min=1e-12)
            self.agent_resting[:, :, asset, opp_side, o:o + width] *= (1 - ratio).unsqueeze(1)
            self.levels[:, asset, opp_side, o:o + width] -= per_level_fill
            self.levels[:, asset, opp_side, o:o + width].clamp_(min=0)

            # IOC: no resting
            return filled_qty, vwap_out, fee_out

        # Slow fallback
        filled_qty = torch.zeros(self.batch_size, device=self.device)
        vwap_out = torch.zeros(self.batch_size, device=self.device)
        fee_out = torch.zeros(self.batch_size, device=self.device)
        for b in range(self.batch_size):
            ob = self.offsets[b, asset].item()
            anchor = self.anchor_prices[b, asset].item()
            lp = price[b].item()
            oq = qty[b].item()
            if oq <= 0:
                continue
            if side == BID:
                mc = int(round((lp - anchor) / self.tick_size))
            else:
                mc = int(round((anchor - lp) / self.tick_size))
            mc = max(0, min(mc, USABLE_LEVELS))
            if mc > 0:
                opp_slice = self.levels[b, asset, opp_side, ob:ob + mc]
                if opp_slice.sum() > 0:
                    cumqty = torch.cumsum(opp_slice, dim=0)
                    capped = torch.minimum(cumqty, torch.tensor(oq, device=self.device))
                    plf = torch.diff(capped, prepend=torch.zeros(1, device=self.device))
                    if opp_side == ASK:
                        lvlp = anchor + (torch.arange(mc, device=self.device, dtype=torch.float32) + 1) * self.tick_size
                    else:
                        lvlp = anchor - (torch.arange(mc, device=self.device, dtype=torch.float32) + 1) * self.tick_size
                    tf = plf.sum().item()
                    if tf > 0:
                        fv = (plf * lvlp).sum().item() / tf
                        ratio = plf / opp_slice.clamp(min=1e-12)
                        self.agent_resting[b, :, asset, opp_side, ob:ob + mc] *= (1 - ratio).unsqueeze(0)
                        self.levels[b, asset, opp_side, ob:ob + mc] -= plf
                        self.levels[b, asset, opp_side, ob:ob + mc].clamp_(min=0)
                        filled_qty[b] = tf
                        vwap_out[b] = fv
                        fee_out[b] = fv * tf * fee_rate
        return filled_qty, vwap_out, fee_out

    # ------------------------------------------------------------------
    # Cancel
    # ------------------------------------------------------------------

    def cancel_agent_orders(self, agent_idx: int) -> None:
        """Remove all resting orders for a specific agent.

        Subtracts the agent's contribution from levels, then zeros the
        agent's agent_resting slice. Used for cancel-and-replace: each
        step, cancel previous orders then submit new ones.

        Args:
            agent_idx: Index into the agent dimension of agent_resting.
        """
        contribution = self.agent_resting[:, agent_idx, :, :, :]  # (B, A, 2, L)
        self.levels -= contribution
        self.levels.clamp_(min=0)  # prevent negative from float rounding
        self.agent_resting[:, agent_idx, :, :, :] = 0

    def cancel_agents_orders(self, agent_indices: torch.Tensor) -> None:
        """Batched cancel — removes resting orders for ALL listed agents.

        Semantically equivalent to a Python loop calling cancel_agent_orders
        for each index, but fuses into two kernel launches (sum-reduce over
        agent slice, then zero-fill) instead of 2 * N. Cancels are
        commutative: each agent writes to a disjoint slot in agent_resting,
        so batching preserves per-step invariants.

        Args:
            agent_indices: 1-D long tensor of agent indices to cancel.
        """
        # (B, K, A, 2, L) slice then reduce to (B, A, 2, L) contribution.
        contribution = self.agent_resting[:, agent_indices, :, :, :].sum(dim=1)
        self.levels -= contribution
        self.levels.clamp_(min=0)
        self.agent_resting[:, agent_indices, :, :, :] = 0

    # ------------------------------------------------------------------
    # Re-centering
    # ------------------------------------------------------------------

    def maybe_recenter(self, current_prices: torch.Tensor) -> None:
        """Re-center grid if prices drifted too far from anchor.

        Uses offset-pointer approach: adjusts the offset integer instead
        of physically moving data. Physical re-center (clear and re-seed)
        only when the offset hits the padding boundary (~once per episode).

        Args:
            current_prices: (batch_size, num_assets) current mid prices.
        """
        drift = current_prices - self.anchor_prices
        drift_ticks = torch.round(drift / self.tick_size).long()
        needs_recenter = torch.abs(drift_ticks) > 50

        if not needs_recenter.any():
            return

        # Adjust offsets and anchors where needed
        new_offsets = self.offsets + torch.where(
            needs_recenter, drift_ticks, torch.zeros_like(self.offsets),
        )
        self.anchor_prices = torch.where(
            needs_recenter, current_prices, self.anchor_prices,
        )

        # Physical re-center if offset near padding boundary
        too_low = new_offsets < GRID_PAD // 2
        too_high = new_offsets > TOTAL_LEVELS - USABLE_LEVELS - GRID_PAD // 2
        needs_physical = too_low | too_high

        if needs_physical.any():
            for b in range(self.batch_size):
                for a in range(self.num_assets):
                    if needs_physical[b, a]:
                        # Clear this book entirely — agents re-quote next step
                        self.levels[b, a, :, :] = 0
                        self.agent_resting[b, :, a, :, :] = 0
                        new_offsets[b, a] = GRID_PAD
                        self.anchor_prices[b, a] = current_prices[b, a]

        self.offsets = new_offsets
        # Offsets just changed — clear the cache so the next
        # refresh_uniform_cache picks up the new layout.
        self._uniform_cache = {}
