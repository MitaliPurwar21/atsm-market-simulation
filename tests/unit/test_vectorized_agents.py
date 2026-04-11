"""Tests for GPU-vectorized agent action computation.

Verifies RL action decode and rule-based logic match the CPU agent code.
"""

from __future__ import annotations

import math

import pytest
import torch

from atsm.envs.vectorized_agents import (
    ManipulatorState,
    PHASE_SPOOF,
    PHASE_WAIT,
    PHASE_TRADE,
    compute_institutional_actions,
    compute_mm_rule_based,
    compute_momentum_rule_based,
    compute_mr_rule_based,
    compute_noise_actions,
    decode_mm_rl_actions,
    decode_zoo_rl_actions,
    precompute_ema_weights,
)
from atsm.envs.vectorized_orderbook import BID, ASK


# -----------------------------------------------------------------------
# RL decode: Market Maker
# -----------------------------------------------------------------------


class TestMmRlDecode:
    def test_output_shapes(self) -> None:
        raw = torch.randn(4, 4)
        mid = torch.full((4,), 100.0)
        bid_p, ask_p, bid_s, ask_s = decode_mm_rl_actions(raw, mid, tick_size=0.01)
        assert bid_p.shape == (4,)
        assert ask_p.shape == (4,)
        assert bid_s.shape == (4,)
        assert ask_s.shape == (4,)

    def test_bid_below_ask_above_mid(self) -> None:
        raw = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        mid = torch.tensor([100.0])
        bid_p, ask_p, _, _ = decode_mm_rl_actions(raw, mid, tick_size=0.01)
        assert bid_p[0].item() < 100.0
        assert ask_p[0].item() > 100.0

    def test_size_clamped(self) -> None:
        raw = torch.tensor([[0.0, 0.0, 0.05, 1.5]])  # size out of [0.1, 1.0]
        mid = torch.tensor([100.0])
        _, _, bid_s, ask_s = decode_mm_rl_actions(raw, mid, tick_size=0.01)
        assert bid_s[0].item() == pytest.approx(1.0, abs=0.01)  # 10 * 0.1
        assert ask_s[0].item() == pytest.approx(10.0, abs=0.01)  # 10 * 1.0


# -----------------------------------------------------------------------
# RL decode: Zoo (Mom/MR/Manip)
# -----------------------------------------------------------------------


class TestZooRlDecode:
    def test_do_nothing(self) -> None:
        action_type = torch.tensor([0])
        raw_cont = torch.tensor([[0.5, 0.5]])
        mid = torch.tensor([100.0])
        side, price, size, has_order = decode_zoo_rl_actions(
            action_type, raw_cont, mid, tick_size=0.01,
        )
        assert not has_order[0].item()

    def test_buy_emits_order(self) -> None:
        action_type = torch.tensor([1])
        raw_cont = torch.tensor([[0.5, 0.5]])
        mid = torch.tensor([100.0])
        side, price, size, has_order = decode_zoo_rl_actions(
            action_type, raw_cont, mid, tick_size=0.01,
        )
        assert has_order[0].item()
        assert side[0].item() == BID
        assert price[0].item() > 100.0  # mid + offset (matches code)

    def test_sell_also_above_mid(self) -> None:
        """Both BUY and SELL use mid + |offset| (matches rl_wrapper.py code)."""
        action_type = torch.tensor([2])
        raw_cont = torch.tensor([[0.5, 0.5]])
        mid = torch.tensor([100.0])
        _, price, _, has_order = decode_zoo_rl_actions(
            action_type, raw_cont, mid, tick_size=0.01,
        )
        assert has_order[0].item()
        assert price[0].item() > 100.0

    def test_manipulator_spoof_no_order(self) -> None:
        """Action types 3-5 emit NO orders (handled by simulator)."""
        for act in [3, 4, 5]:
            action_type = torch.tensor([act])
            raw_cont = torch.tensor([[0.5, 0.5]])
            mid = torch.tensor([100.0])
            _, _, _, has_order = decode_zoo_rl_actions(
                action_type, raw_cont, mid, tick_size=0.01, base_order_size=10.0,
            )
            assert not has_order[0].item()


# -----------------------------------------------------------------------
# Rule-based: Market Maker (A-S)
# -----------------------------------------------------------------------


class TestMmRuleBased:
    def test_bid_below_ask(self) -> None:
        mid = torch.tensor([100.0])
        prices = torch.full((1, 50), 100.0)
        # Add some variation for non-zero sigma
        prices[0, -5:] = torch.tensor([100.01, 99.99, 100.02, 99.98, 100.0])
        inv = torch.tensor([0.0])
        bid, ask, _, _, _, _ = compute_mm_rule_based(
            mid, prices, inv, step=500, episode_length=1000,
            base_gamma=0.1, aggressiveness=1.0, kappa=1.5,
            max_inventory=100.0, tick_size=0.01,
        )
        assert bid[0].item() < ask[0].item()

    def test_inventory_skews_quotes(self) -> None:
        """Long inventory should push reservation price down (wider bid)."""
        mid = torch.tensor([100.0])
        # Need enough volatility for sigma^2 to make inventory term matter
        torch.manual_seed(42)
        prices = 100.0 + torch.randn(1, 50) * 0.5  # realistic vol

        bid_flat, _, _, _, _, _ = compute_mm_rule_based(
            mid, prices, torch.tensor([0.0]), step=500, episode_length=1000,
            base_gamma=0.1, aggressiveness=1.0, kappa=1.5,
            max_inventory=100.0, tick_size=0.01,
        )
        bid_long, _, _, _, _, _ = compute_mm_rule_based(
            mid, prices, torch.tensor([50.0]), step=500, episode_length=1000,
            base_gamma=0.1, aggressiveness=1.0, kappa=1.5,
            max_inventory=100.0, tick_size=0.01,
        )
        # Long inventory → reservation drops → bid drops
        assert bid_long[0].item() < bid_flat[0].item()

    def test_max_inventory_suppresses_bid(self) -> None:
        """At max inventory, bid qty should be 0."""
        mid = torch.tensor([100.0])
        prices = torch.full((1, 50), 100.0)
        inv = torch.tensor([100.0])  # at max
        _, _, bid_qty, _, bid_mask, _ = compute_mm_rule_based(
            mid, prices, inv, step=500, episode_length=1000,
            base_gamma=0.1, aggressiveness=1.0, kappa=1.5,
            max_inventory=100.0, tick_size=0.01,
        )
        assert not bid_mask[0].item()
        assert bid_qty[0].item() == 0.0


# -----------------------------------------------------------------------
# Rule-based: Momentum (EMA)
# -----------------------------------------------------------------------


class TestMomentumRuleBased:
    def test_uptrend_buys(self) -> None:
        """Rising prices → positive signal → BUY."""
        prices = torch.linspace(98.0, 102.0, 50).unsqueeze(0)  # uptrend
        mid = torch.tensor([102.0])
        inv = torch.tensor([0.0])
        fast_w = precompute_ema_weights(50, span=10, device=torch.device("cpu"))
        slow_w = precompute_ema_weights(50, span=50, device=torch.device("cpu"))

        side, price, size, has_order = compute_momentum_rule_based(
            mid, prices, inv, fast_w, slow_w,
            base_threshold=0.01, aggressiveness=1.0,
            max_position=200.0, tick_size=0.01,
        )
        assert has_order[0].item()
        assert side[0].item() == BID  # buy

    def test_flat_prices_no_order(self) -> None:
        """All identical prices → no order."""
        prices = torch.full((1, 50), 100.0)
        mid = torch.tensor([100.0])
        inv = torch.tensor([0.0])
        fast_w = precompute_ema_weights(50, span=10, device=torch.device("cpu"))
        slow_w = precompute_ema_weights(50, span=50, device=torch.device("cpu"))

        _, _, _, has_order = compute_momentum_rule_based(
            mid, prices, inv, fast_w, slow_w,
            base_threshold=0.01, aggressiveness=1.0,
            max_position=200.0, tick_size=0.01,
        )
        assert not has_order[0].item()

    def test_size_floors_at_one(self) -> None:
        """Size should be at least 1.0."""
        # Very weak signal just above threshold
        prices = torch.full((1, 50), 100.0)
        prices[0, -1] = 100.06  # tiny bump
        mid = torch.tensor([100.06])
        inv = torch.tensor([199.0])  # near max, small capacity
        fast_w = precompute_ema_weights(50, span=10, device=torch.device("cpu"))
        slow_w = precompute_ema_weights(50, span=50, device=torch.device("cpu"))

        _, _, size, has_order = compute_momentum_rule_based(
            mid, prices, inv, fast_w, slow_w,
            base_threshold=0.0001, aggressiveness=1.0,
            max_position=200.0, tick_size=0.01,
        )
        if has_order[0].item():
            assert size[0].item() >= 1.0


# -----------------------------------------------------------------------
# Rule-based: Mean Reversion (Z-score)
# -----------------------------------------------------------------------


class TestMrRuleBased:
    def test_low_z_buys(self) -> None:
        """Price far below mean → negative z → BUY."""
        # Realistic prices with std ≈ 0.5 and mean ≈ 100
        torch.manual_seed(42)
        prices = 100.0 + torch.randn(1, 50) * 0.5
        mid = torch.tensor([97.0])  # well below mean → z << -1.5
        inv = torch.tensor([0.0])

        side, price, size, has_order = compute_mr_rule_based(
            mid, prices, inv, base_z_threshold=1.5, aggressiveness=1.0,
            max_position=200.0, tick_size=0.01,
        )
        assert has_order[0].item()
        assert side[0].item() == BID

    def test_high_z_sells(self) -> None:
        """Price far above mean → positive z → SELL."""
        torch.manual_seed(42)
        prices = 100.0 + torch.randn(1, 50) * 0.5
        mid = torch.tensor([103.0])  # well above mean → z >> 1.5
        inv = torch.tensor([0.0])

        side, _, _, has_order = compute_mr_rule_based(
            mid, prices, inv, base_z_threshold=1.5, aggressiveness=1.0,
            max_position=200.0, tick_size=0.01,
        )
        assert has_order[0].item()
        assert side[0].item() == ASK

    def test_z_within_threshold_no_order(self) -> None:
        """Price near mean → z within threshold → no order."""
        prices = torch.full((1, 50), 100.0)
        mid = torch.tensor([100.01])  # very close to mean
        inv = torch.tensor([0.0])

        _, _, _, has_order = compute_mr_rule_based(
            mid, prices, inv, base_z_threshold=1.5, aggressiveness=1.0,
            max_position=200.0, tick_size=0.01,
        )
        assert not has_order[0].item()


# -----------------------------------------------------------------------
# Rule-based: Noise
# -----------------------------------------------------------------------


class TestNoiseActions:
    def test_output_shapes(self) -> None:
        gen = torch.Generator().manual_seed(42)
        mid = torch.full((100,), 100.0)
        side, price, size, has_order, cancel = compute_noise_actions(
            mid, aggressiveness=1.0, tick_size=0.01, gen=gen,
            device=torch.device("cpu"),
        )
        assert side.shape == (100,)
        assert has_order.shape == (100,)
        assert cancel.shape == (100,)

    def test_some_orders_some_cancel_some_nothing(self) -> None:
        """With 100 agents, should see a mix of actions."""
        gen = torch.Generator().manual_seed(42)
        mid = torch.full((1000,), 100.0)
        _, _, _, has_order, cancel = compute_noise_actions(
            mid, aggressiveness=1.0, tick_size=0.01, gen=gen,
            device=torch.device("cpu"),
        )
        # With default probs: 40% nothing, 25% buy, 25% sell, 10% cancel
        n_orders = has_order.sum().item()
        n_cancel = cancel.sum().item()
        assert n_orders > 200  # ~50% should have orders
        assert n_cancel > 30   # ~10% should cancel

    def test_size_within_bounds(self) -> None:
        gen = torch.Generator().manual_seed(42)
        mid = torch.full((500,), 100.0)
        _, _, size, _, _ = compute_noise_actions(
            mid, aggressiveness=1.0, tick_size=0.01, gen=gen,
            device=torch.device("cpu"),
        )
        assert (size >= 1.0).all()
        assert (size <= 50.0).all()


# -----------------------------------------------------------------------
# Rule-based: Institutional (TWAP)
# -----------------------------------------------------------------------


class TestInstitutionalActions:
    def test_buy_target_buys(self) -> None:
        """Positive remaining target → BUY orders."""
        mid = torch.tensor([100.0])
        # remaining=500, step=900 → steps_left=100 → per_step=5.0 > 1.0
        remaining = torch.tensor([500.0])
        vol_hist = torch.full((1, 20), 0.002)

        side, price, size, has_order = compute_institutional_actions(
            mid, remaining, step=900, episode_length=1000,
            vol_history=vol_hist, volatility_adaptive=True,
            volatility_threshold=2.0, tick_size=0.01,
        )
        assert has_order[0].item()
        assert side[0].item() == BID
        assert price[0].item() == pytest.approx(100.01, abs=0.001)

    def test_sell_target_sells(self) -> None:
        """Negative remaining target → SELL orders."""
        mid = torch.tensor([100.0])
        # remaining=-500, step=900 → per_step=-5.0
        remaining = torch.tensor([-500.0])
        vol_hist = torch.full((1, 20), 0.002)

        side, _, _, has_order = compute_institutional_actions(
            mid, remaining, step=900, episode_length=1000,
            vol_history=vol_hist, volatility_adaptive=True,
            volatility_threshold=2.0, tick_size=0.01,
        )
        assert has_order[0].item()
        assert side[0].item() == ASK

    def test_vol_adaptive_halves_size(self) -> None:
        """High current vol → per_step halved."""
        mid = torch.tensor([100.0])
        # remaining=1000, step=900, steps_left=100 → per_step=10.0
        # With halving: per_step=5.0 → size=5.0
        # Without halving: per_step=10.0 → size=10.0
        remaining = torch.tensor([1000.0])
        vol_hist = torch.full((1, 20), 0.002)
        vol_hist[0, -1] = 0.01  # current vol = 5x average

        _, _, size_adaptive, _ = compute_institutional_actions(
            mid, remaining, step=900, episode_length=1000,
            vol_history=vol_hist, volatility_adaptive=True,
            volatility_threshold=2.0, tick_size=0.01,
        )

        vol_hist_flat = torch.full((1, 20), 0.002)
        _, _, size_normal, _ = compute_institutional_actions(
            mid, remaining, step=900, episode_length=1000,
            vol_history=vol_hist_flat, volatility_adaptive=True,
            volatility_threshold=2.0, tick_size=0.01,
        )
        # 5.0 < 10.0
        assert size_adaptive[0].item() < size_normal[0].item()

    def test_warmup_skips_vol_adaptive(self) -> None:
        """Vol-adaptive doesn't activate until step > 5."""
        mid = torch.tensor([100.0])
        remaining = torch.tensor([900.0])
        vol_hist = torch.full((1, 20), 0.002)
        vol_hist[0, -1] = 0.01  # high vol but early step

        _, _, size_early, _ = compute_institutional_actions(
            mid, remaining, step=3, episode_length=1000,
            vol_history=vol_hist, volatility_adaptive=True,
            volatility_threshold=2.0, tick_size=0.01,
        )
        _, _, size_normal, _ = compute_institutional_actions(
            mid, remaining, step=3, episode_length=1000,
            vol_history=torch.full((1, 20), 0.002), volatility_adaptive=True,
            volatility_threshold=2.0, tick_size=0.01,
        )
        # Before warmup, vol-adaptive shouldn't fire
        assert size_early[0].item() == pytest.approx(size_normal[0].item(), abs=0.01)


# -----------------------------------------------------------------------
# Manipulator state machine
# -----------------------------------------------------------------------


class TestManipulatorState:
    def test_initial_phase_is_spoof(self) -> None:
        gen = torch.Generator().manual_seed(42)
        ms = ManipulatorState(N=4, device=torch.device("cpu"), gen=gen)
        ms.reset()
        assert (ms.phase == PHASE_SPOOF).all()

    def test_spoof_emits_order(self) -> None:
        gen = torch.Generator().manual_seed(42)
        ms = ManipulatorState(N=1, device=torch.device("cpu"), gen=gen)
        ms.reset()
        mid = torch.tensor([100.0])
        _, _, _, has_order, cancel, is_market = ms.step(mid, tick_size=0.01)
        assert has_order[0].item()
        assert not cancel[0].item()
        assert not is_market[0].item()  # SPOOF uses LIMIT

    def test_phase_transitions(self) -> None:
        """After enough steps, should cycle through SPOOF→WAIT→TRADE."""
        gen = torch.Generator().manual_seed(42)
        ms = ManipulatorState(N=1, device=torch.device("cpu"), gen=gen)
        ms.reset()
        mid = torch.tensor([100.0])

        phases_seen = set()
        for _ in range(20):
            ms.step(mid, tick_size=0.01)
            phases_seen.add(ms.phase[0].item())

        # Should have seen all 3 phases
        assert PHASE_SPOOF in phases_seen
        assert PHASE_WAIT in phases_seen
        assert PHASE_TRADE in phases_seen

    def test_trade_cancels_spoofs(self) -> None:
        """TRADE phase should set cancel_spoofs=True."""
        gen = torch.Generator().manual_seed(42)
        ms = ManipulatorState(N=1, device=torch.device("cpu"), gen=gen)
        ms.reset()
        mid = torch.tensor([100.0])

        found_cancel = False
        for _ in range(20):
            _, _, _, _, cancel, is_market = ms.step(mid, tick_size=0.01)
            if cancel[0].item():
                found_cancel = True
                assert is_market[0].item()  # TRADE uses MARKET
                break
        assert found_cancel

    def test_direction_flips(self) -> None:
        """Direction should flip after each TRADE phase."""
        gen = torch.Generator().manual_seed(42)
        ms = ManipulatorState(N=1, device=torch.device("cpu"), gen=gen)
        ms.reset()
        mid = torch.tensor([100.0])

        directions = []
        for _ in range(30):
            ms.step(mid, tick_size=0.01)
            if ms.phase[0].item() == PHASE_SPOOF:
                directions.append(ms.direction[0].item())

        # Should have seen both directions
        assert 0 in directions and 1 in directions


# -----------------------------------------------------------------------
# EMA weight precomputation
# -----------------------------------------------------------------------


class TestEmaWeights:
    def test_weights_sum_approximately_one(self) -> None:
        """EMA weights should sum to approximately 1.0."""
        w = precompute_ema_weights(50, span=10, device=torch.device("cpu"))
        assert w.sum().item() == pytest.approx(1.0, abs=0.01)

    def test_matches_sequential_ema(self) -> None:
        """Dot product with weights matches sequential EMA final value."""
        import numpy as np
        prices_np = np.array([100.0 + i * 0.1 for i in range(50)])
        prices_t = torch.tensor(prices_np, dtype=torch.float32)

        for span in [10, 50]:
            w = precompute_ema_weights(50, span=span, device=torch.device("cpu"))
            dot_result = (w * prices_t).sum().item()

            # Sequential EMA for reference
            alpha = 2.0 / (span + 1)
            ema = prices_np[0]
            for i in range(1, 50):
                ema = alpha * prices_np[i] + (1 - alpha) * ema
            assert dot_result == pytest.approx(ema, abs=1e-4)
