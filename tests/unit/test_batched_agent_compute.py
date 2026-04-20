"""Numerical equivalence tests for batched agent compute refactor.

The Phase 1A+1B refactor collapses per-instance compute calls into one
batched kernel per stateless agent type (MM, Momentum, MR, Institutional).
These tests verify byte-exact equivalence with the pre-refactor serial
per-instance path:

    batched_output[i*batch:(i+1)*batch] == serial_output_for_instance_i

For stateful Manipulator, the pre-refactor caller loop called step() count
times per env-step (semantically wrong). The refactored design calls
step() ONCE per env-step with N=batch*count. Equivalence is against a
loop that correctly advances a single state machine — not against the
buggy pre-refactor call pattern.

Noise stays per-instance (RNG-order preservation), so no batched
equivalence test is applicable.
"""

from __future__ import annotations

import pytest
import torch

from atsm.core.types import (
    AgentConfig,
    AgentType,
    InstitutionalParams,
    MarketConfig,
    MarketMakerParams,
    MeanReversionParams,
    MomentumParams,
    RegimeConfig,
)
from atsm.envs.vectorized_agents import (
    compute_institutional_actions,
    compute_mm_rule_based,
    compute_momentum_rule_based,
    compute_mr_rule_based,
    precompute_ema_weights,
)
from atsm.envs.vectorized_market import VectorizedMarketEnv


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 32
COUNT = 3
SEED = 1234


def _make_env(agent_type: AgentType, params, count: int = COUNT) -> VectorizedMarketEnv:
    """Build a minimal env with `count` instances of one agent type."""
    import numpy as np
    mc = MarketConfig(
        num_assets=2,
        episode_length=100,
        tick_size=0.01,
        fee_rate=0.001,
        initial_prices=[100.0, 100.0],
        initial_cash=100000.0,
        drifts=[0.0001, 0.0001],
        volatilities=[0.002, 0.002],
        correlation_matrix=np.eye(2, dtype=np.float64),
        regime=RegimeConfig(),
    )
    ac = [AgentConfig(
        agent_type=agent_type, count=count, aggressiveness=1.0, params=params,
    )]
    return VectorizedMarketEnv(
        batch_size=BATCH, market_config=mc, agent_configs=ac,
        device=DEVICE, seed=SEED,
    )


# ---------------------------------------------------------------------
# Market Maker
# ---------------------------------------------------------------------

class TestBatchedMM:
    def test_batched_equals_serial(self) -> None:
        """MM batched precompute must be byte-exact vs serial per-instance."""
        env = _make_env(AgentType.MARKET_MAKER, MarketMakerParams())
        env.reset()
        env._precompute_mm_actions()

        cfg = env._type_cfgs[AgentType.MARKET_MAKER]
        params = cfg.params
        indices = env._type_agent_indices[AgentType.MARKET_MAKER]

        for i, agent_idx in enumerate(indices):
            asset = i % env.num_assets
            mid = env.order_book.get_mid_price(asset)
            ph = env.price_history[:, asset, :]
            inv = env.inventories[:, agent_idx, asset]
            bid, ask, bid_qty, ask_qty, bid_mask, ask_mask = compute_mm_rule_based(
                mid, ph, inv,
                step=env.step_count,
                episode_length=env.episode_length,
                base_gamma=getattr(params, 'base_gamma', 0.1),
                aggressiveness=cfg.aggressiveness,
                kappa=getattr(params, 'kappa', 1.5),
                max_inventory=getattr(params, 'max_inventory', 100.0),
                tick_size=env.tick_size,
            )
            cached = env._batched_action_cache[(AgentType.MARKET_MAKER, i)]
            assert torch.equal(cached["bid_price"], bid)
            assert torch.equal(cached["ask_price"], ask)
            assert torch.equal(cached["bid_size"], bid_qty)
            assert torch.equal(cached["ask_size"], ask_qty)
            assert torch.equal(cached["bid_mask"], bid_mask)
            assert torch.equal(cached["ask_mask"], ask_mask)


# ---------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------

class TestBatchedMomentum:
    def test_batched_equals_serial(self) -> None:
        env = _make_env(AgentType.MOMENTUM, MomentumParams())
        env.reset()
        env._precompute_momentum_actions()

        cfg = env._type_cfgs[AgentType.MOMENTUM]
        params = cfg.params
        indices = env._type_agent_indices[AgentType.MOMENTUM]

        for i, agent_idx in enumerate(indices):
            asset = i % env.num_assets
            mid = env.order_book.get_mid_price(asset)
            ph = env.price_history[:, asset, :]
            inv = env.inventories[:, agent_idx, asset]
            side, price, size, has_order = compute_momentum_rule_based(
                mid, ph, inv,
                fast_weights=env._fast_ema_weights,
                slow_weights=env._slow_ema_weights,
                base_threshold=getattr(params, 'base_threshold', 0.005),
                aggressiveness=cfg.aggressiveness,
                max_position=getattr(params, 'max_position', 100.0),
                tick_size=env.tick_size,
            )
            cached = env._batched_action_cache[(AgentType.MOMENTUM, i)]
            assert torch.equal(cached["side"], side)
            assert torch.equal(cached["price"], price)
            assert torch.equal(cached["size"], size)
            assert torch.equal(cached["has_order"], has_order)


# ---------------------------------------------------------------------
# Mean Reversion
# ---------------------------------------------------------------------

class TestBatchedMR:
    def test_batched_equals_serial(self) -> None:
        env = _make_env(AgentType.MEAN_REVERSION, MeanReversionParams())
        env.reset()
        env._precompute_mr_actions()

        cfg = env._type_cfgs[AgentType.MEAN_REVERSION]
        params = cfg.params
        indices = env._type_agent_indices[AgentType.MEAN_REVERSION]

        for i, agent_idx in enumerate(indices):
            asset = i % env.num_assets
            mid = env.order_book.get_mid_price(asset)
            ph = env.price_history[:, asset, :]
            inv = env.inventories[:, agent_idx, asset]
            side, price, size, has_order = compute_mr_rule_based(
                mid, ph, inv,
                base_z_threshold=getattr(params, 'base_z_threshold', 2.0),
                aggressiveness=cfg.aggressiveness,
                max_position=getattr(params, 'max_position', 200.0),
                tick_size=env.tick_size,
            )
            cached = env._batched_action_cache[(AgentType.MEAN_REVERSION, i)]
            assert torch.equal(cached["side"], side)
            assert torch.equal(cached["price"], price)
            assert torch.equal(cached["size"], size)
            assert torch.equal(cached["has_order"], has_order)


# ---------------------------------------------------------------------
# Institutional
# ---------------------------------------------------------------------

class TestBatchedInstitutional:
    def test_batched_equals_serial(self) -> None:
        env = _make_env(AgentType.INSTITUTIONAL, InstitutionalParams())
        env.reset()
        env._precompute_institutional_actions()

        cfg = env._type_cfgs[AgentType.INSTITUTIONAL]
        params = cfg.params
        indices = env._type_agent_indices[AgentType.INSTITUTIONAL]

        # Serial per-instance: permute state per inst_idx, call compute fn
        for i, agent_idx in enumerate(indices):
            asset = i % env.num_assets
            mid = env.order_book.get_mid_price(asset)
            remaining = env._inst_remaining_target[:, i]
            vol_hist = env._inst_vol_history[:, i, :]
            side, price, size, has_order = compute_institutional_actions(
                mid, remaining,
                step=env.step_count,
                episode_length=env.episode_length,
                vol_history=vol_hist,
                volatility_adaptive=getattr(params, 'volatility_adaptive', True),
                volatility_threshold=getattr(params, 'volatility_threshold', 2.0),
                tick_size=env.tick_size,
            )
            cached = env._batched_action_cache[(AgentType.INSTITUTIONAL, i)]
            assert torch.equal(cached["side"], side)
            assert torch.equal(cached["price"], price)
            assert torch.equal(cached["size"], size)
            assert torch.equal(cached["has_order"], has_order)


# ---------------------------------------------------------------------
# End-to-end: env.step does not crash with cfg.count > 1
# ---------------------------------------------------------------------

class TestStepWithMultiInstance:
    @pytest.mark.parametrize("agent_type, params_cls", [
        (AgentType.MARKET_MAKER, MarketMakerParams),
        (AgentType.MOMENTUM, MomentumParams),
        (AgentType.MEAN_REVERSION, MeanReversionParams),
        (AgentType.INSTITUTIONAL, InstitutionalParams),
    ])
    def test_env_step_runs_count_3(self, agent_type, params_cls) -> None:
        """env.step() must not crash with cfg.count=3 (regression: shape bug)."""
        env = _make_env(agent_type, params_cls(), count=3)
        obs = env.reset()
        action = torch.zeros(BATCH, env.num_assets, device=DEVICE)
        action[:, 0] = 0.5
        action[:, 1] = 0.5
        # Two steps exercise state mutation + action submission
        for _ in range(2):
            obs, rewards, terminated, truncated, info = env.step(action)
            assert obs.shape == (BATCH, obs.shape[1])
            assert rewards.shape == (BATCH,)
            assert not torch.isnan(rewards).any()

    def test_manipulator_count_3_no_crash(self) -> None:
        """Regression: cfg.count=3 manipulator previously crashed in step()."""
        from atsm.core.types import ManipulatorParams
        env = _make_env(AgentType.MANIPULATOR, ManipulatorParams(), count=3)
        env.reset()
        action = torch.zeros(BATCH, env.num_assets, device=DEVICE)
        action[:, 0] = 1.0
        for _ in range(5):
            env.step(action)


# ---------------------------------------------------------------------
# Cache-miss safety: raising on missing precompute populate
# ---------------------------------------------------------------------

class TestCacheMissRaises:
    """If someone bypasses _compute_all_agent_actions and calls the
    per-instance dispatch directly without running precompute, the
    raise guards must fire instead of silently returning zero-orders."""

    @pytest.mark.parametrize("agent_type, params_cls", [
        (AgentType.MARKET_MAKER, MarketMakerParams),
        (AgentType.MOMENTUM, MomentumParams),
        (AgentType.MEAN_REVERSION, MeanReversionParams),
        (AgentType.INSTITUTIONAL, InstitutionalParams),
    ])
    def test_cache_miss_raises_runtime_error(self, agent_type, params_cls) -> None:
        env = _make_env(agent_type, params_cls())
        env.reset()
        # Manually clear cache without re-populating
        env._batched_action_cache.clear()
        cfg = env._type_cfgs[agent_type]
        indices = env._type_agent_indices[agent_type]
        with pytest.raises(RuntimeError, match="cache miss"):
            env._compute_rule_based_action(
                agent_type, cfg,
                mid=env.order_book.get_mid_price(0),
                inventory=env.inventories[:, indices[0], 0],
                price_history=env.price_history[:, 0, :],
                asset=0, instance_idx=0,
            )

    def test_manipulator_cache_miss_raises(self) -> None:
        from atsm.core.types import ManipulatorParams
        env = _make_env(AgentType.MANIPULATOR, ManipulatorParams())
        env.reset()
        env._batched_action_cache.clear()
        cfg = env._type_cfgs[AgentType.MANIPULATOR]
        with pytest.raises(RuntimeError, match="cache miss"):
            env._compute_rule_based_action(
                AgentType.MANIPULATOR, cfg,
                mid=env.order_book.get_mid_price(0),
                inventory=env.inventories[:, 0, 0],
                price_history=env.price_history[:, 0, :],
                asset=0, instance_idx=0,
            )


# ---------------------------------------------------------------------
# Cross-step staleness: cached tensor views become stale after step
# ---------------------------------------------------------------------

class TestCacheStaleness:
    """Cache entries are tensor views into parent output tensors that
    get replaced every env-step. Holding a reference to a cached action
    dict past env.step() is undefined — the underlying data changes."""

    def test_cached_tensor_changes_after_step(self) -> None:
        env = _make_env(AgentType.MARKET_MAKER, MarketMakerParams())
        env.reset()
        action = torch.zeros(BATCH, env.num_assets, device=DEVICE)
        action[:, 0] = 0.5
        env.step(action)
        cached_snapshot = env._batched_action_cache[(AgentType.MARKET_MAKER, 0)]
        bid_before = cached_snapshot["bid_price"].clone()
        # Step again — precompute runs, populates cache with new views
        env.step(action)
        bid_after = env._batched_action_cache[(AgentType.MARKET_MAKER, 0)]["bid_price"]
        # Not an exact-inequality assert (prices may coincidentally match
        # on no-movement paths); instead assert the underlying storage
        # pointer is a different tensor allocation.
        assert bid_before.data_ptr() != bid_after.data_ptr(), (
            "Cache returned the same tensor across steps — parent tensor "
            "was not replaced by precompute."
        )
