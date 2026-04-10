"""Unit tests for the Avellaneda-Stoikov market maker.

Gate 4: A-S formula matches hand-calculated reference values.
Source: PLAN Part 14, Step 10

Reference values verified with sympy against Avellaneda & Stoikov (2008).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from atsm.agents.zoo.market_maker import MarketMakerAgent
from atsm.core.types import AgentConfig, AgentType, MarketMakerParams, OrderSide, ZOO_OBS_DIM


def _make_mm(
    gamma: float = 0.1,
    kappa: float = 1.5,
    max_inventory: int = 100,
    aggressiveness: float = 0.0,
) -> MarketMakerAgent:
    """Helper to create a market maker with specific params.

    Note: effective gamma = base_gamma * (1 + aggressiveness).
    With aggressiveness=0.0, effective gamma = base_gamma.
    """
    params = MarketMakerParams(
        base_gamma=gamma, max_inventory=max_inventory, kappa=kappa
    )
    config = AgentConfig(
        agent_type=AgentType.MARKET_MAKER,
        count=1,
        aggressiveness=aggressiveness,
        params=params,
    )
    return MarketMakerAgent(
        agent_id=0,
        agent_type=AgentType.MARKET_MAKER,
        config=config,
        seed=42,
        episode_length=1000,
    )


class TestASFormula:
    """Gate 4: Verify A-S formula against hand-calculated reference values.

    Reference values computed with sympy:
        r = mid - q * gamma * sigma^2 * (T - t)
        delta = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/kappa)
    """

    def test_reference_1_standard_params(self) -> None:
        """Reference 1: mid=100, q=5, gamma=0.1, sigma=0.01, T-t=500, kappa=1.5.

        Sympy-verified values:
            reservation = 99.975
            spread = 1.295770422...
            bid = 99.327114789...
            ask = 100.622885211...
        """
        mm = _make_mm(gamma=0.1, kappa=1.5, aggressiveness=0.0)

        r, delta = mm.compute_reservation_and_spread(
            mid_price=100.0, inventory=5.0, sigma=0.01, time_remaining=500
        )

        assert r == pytest.approx(99.975, abs=1e-8)
        assert delta == pytest.approx(1.2957704228, abs=1e-6)

        bid = r - delta / 2
        ask = r + delta / 2
        assert bid == pytest.approx(99.3271147886, abs=1e-6)
        assert ask == pytest.approx(100.6228852114, abs=1e-6)

    def test_reference_2_negative_inventory(self) -> None:
        """Reference 2: mid=50, q=-10, gamma=0.2, sigma=0.02, T-t=800, kappa=2.0.

        With negative inventory, reservation price shifts UP (want to buy back).
        Sympy-verified values:
            reservation = 50.64
            spread = 1.017101798...
        """
        mm = _make_mm(gamma=0.2, kappa=2.0, aggressiveness=0.0)

        r, delta = mm.compute_reservation_and_spread(
            mid_price=50.0, inventory=-10.0, sigma=0.02, time_remaining=800
        )

        assert r == pytest.approx(50.64, abs=1e-8)
        assert delta == pytest.approx(1.0171017980, abs=1e-6)

    def test_reference_3_zero_inventory(self) -> None:
        """With zero inventory, reservation price equals mid-price."""
        mm = _make_mm(gamma=0.1, kappa=1.5, aggressiveness=0.0)

        r, delta = mm.compute_reservation_and_spread(
            mid_price=100.0, inventory=0.0, sigma=0.01, time_remaining=500
        )

        assert r == pytest.approx(100.0, abs=1e-10)

    def test_spread_always_positive(self) -> None:
        """Optimal spread should always be positive for valid parameters."""
        mm = _make_mm(gamma=0.1, kappa=1.5)

        for sigma in [0.001, 0.01, 0.1]:
            for t_rem in [1, 100, 500, 999]:
                _, delta = mm.compute_reservation_and_spread(
                    mid_price=100.0, inventory=0.0, sigma=sigma, time_remaining=t_rem
                )
                assert delta > 0, f"Spread not positive: sigma={sigma}, t_rem={t_rem}"


class TestASAggressiveness:
    def test_higher_aggressiveness_shifts_reservation(self) -> None:
        """Higher gamma -> larger inventory adjustment in reservation price.

        With positive inventory, higher gamma pushes reservation price
        further below mid (more eager to sell inventory).
        """
        mm_low = _make_mm(gamma=0.1, aggressiveness=0.0)   # effective gamma = 0.1
        mm_high = _make_mm(gamma=0.1, aggressiveness=1.0)  # effective gamma = 0.2

        r_low, _ = mm_low.compute_reservation_and_spread(
            mid_price=100.0, inventory=10.0, sigma=0.01, time_remaining=500
        )
        r_high, _ = mm_high.compute_reservation_and_spread(
            mid_price=100.0, inventory=10.0, sigma=0.01, time_remaining=500
        )

        # Higher gamma + positive inventory -> lower reservation price
        assert r_high < r_low

    def test_effective_gamma_formula(self) -> None:
        """gamma = base_gamma * (1 + aggressiveness)."""
        mm = _make_mm(gamma=0.1, aggressiveness=1.5)
        assert mm.gamma == pytest.approx(0.1 * (1 + 1.5))


class TestASOrderGeneration:
    def test_generates_bid_and_ask(self) -> None:
        """Market maker should post both bid and ask."""
        mm = _make_mm()
        obs = np.zeros(ZOO_OBS_DIM)
        obs[0] = 99.99; obs[1] = 10.0   # best bid
        obs[10] = 100.01; obs[11] = 10.0  # best ask
        obs[20:70] = np.linspace(99.5, 100.0, 50)  # price history with some variation

        mm.observe(obs)
        orders = mm.act()

        assert len(orders) == 2
        sides = {o.side for o in orders}
        assert OrderSide.BUY in sides
        assert OrderSide.SELL in sides

    def test_position_limit_suppresses_bid(self) -> None:
        """At max long inventory, should not post a bid."""
        mm = _make_mm(max_inventory=100)
        mm.inventory = 100.0  # at max long

        obs = np.zeros(ZOO_OBS_DIM)
        obs[0] = 99.99; obs[1] = 10.0
        obs[10] = 100.01; obs[11] = 10.0
        obs[20:70] = 100.0

        mm.observe(obs)
        orders = mm.act()

        sides = [o.side for o in orders]
        assert OrderSide.BUY not in sides
        assert OrderSide.SELL in sides

    def test_position_limit_suppresses_ask(self) -> None:
        """At max short inventory, should not post an ask."""
        mm = _make_mm(max_inventory=100)
        mm.inventory = -100.0  # at max short

        obs = np.zeros(ZOO_OBS_DIM)
        obs[0] = 99.99; obs[1] = 10.0
        obs[10] = 100.01; obs[11] = 10.0
        obs[20:70] = 100.0

        mm.observe(obs)
        orders = mm.act()

        sides = [o.side for o in orders]
        assert OrderSide.SELL not in sides
        assert OrderSide.BUY in sides

    def test_cancel_and_replace_each_step(self) -> None:
        """Outstanding orders should be cancelled each step."""
        mm = _make_mm()

        obs = np.zeros(ZOO_OBS_DIM)
        obs[0] = 99.99; obs[1] = 10.0
        obs[10] = 100.01; obs[11] = 10.0
        obs[20:70] = 100.0

        # Step 1: place orders
        mm.observe(obs)
        orders1 = mm.act()
        assert len(orders1) == 2
        assert len(mm._outstanding_orders) == 2

        # Step 2: cancel_orders should return step 1's IDs
        mm.observe(obs)
        cancel_ids = mm.cancel_orders()
        assert len(cancel_ids) == 2
        assert len(mm._outstanding_orders) == 0

        # New orders
        orders2 = mm.act()
        assert len(orders2) == 2

    def test_bid_below_ask(self) -> None:
        """Bid price should always be below ask price."""
        mm = _make_mm()

        obs = np.zeros(ZOO_OBS_DIM)
        obs[0] = 99.99; obs[1] = 10.0
        obs[10] = 100.01; obs[11] = 10.0
        obs[20:70] = np.linspace(99.0, 100.0, 50)

        mm.observe(obs)
        orders = mm.act()

        bid_price = None
        ask_price = None
        for o in orders:
            if o.side == OrderSide.BUY:
                bid_price = o.price
            elif o.side == OrderSide.SELL:
                ask_price = o.price

        if bid_price is not None and ask_price is not None:
            assert bid_price < ask_price, f"bid={bid_price} >= ask={ask_price}"
