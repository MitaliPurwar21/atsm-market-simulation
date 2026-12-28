"""Numerical equivalence harness for VectorizedMarketEnv refactor.

Captures complete mutable state via programmatic attr-scan so that refactors
(batched cancel, asset-fused submit, non-crossing agent batch, student
vectorization) can be proven bit-exact against the pre-refactor baseline.

Run pattern:
    pytest tests/unit/test_refactor_equivalence.py

The golden file is created on first run (skipped) and asserted on subsequent
runs. Rounding differs between CPUs, so the file is local to each machine and
not committed. Delete it to regenerate after intentional semantic edits.

Seed discipline:
* torch.manual_seed(GLOBAL_SEED) — global RNG used by torch.randperm inside
  vectorized_market.step (verified via gemini analysis of step L519).
* VectorizedMarketEnv(seed=ENV_SEED) — seeds env._gen (price process, noise
  agent, manipulator, institutional init).
* np.random.seed — any numpy-side RNG (defensive).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from atsm.core.types import (
    AgentConfig,
    AgentType,
    MarketConfig,
    MarketMakerParams,
    MomentumParams,
    NoiseParams,
    RegimeConfig,
)
from atsm.envs.vectorized_market import VectorizedMarketEnv

GOLDEN_PATH = Path(__file__).parent / "_refactor_equivalence_golden.pt"
GLOBAL_SEED = 1234
ENV_SEED = 5678
BATCH_SIZE = 8
NUM_ASSETS = 3
NUM_STEPS = 50


def _build_env() -> VectorizedMarketEnv:
    """Build deterministic small env covering crossing + non-crossing paths.

    Mix of MM (resting liquidity), momentum (crossing), noise (random market
    orders) ensures every code path in submit_limit_order exercises.
    """
    market_config = MarketConfig(
        num_assets=NUM_ASSETS,
        episode_length=NUM_STEPS + 10,
        tick_size=0.01,
        fee_rate=0.001,
        initial_prices=[100.0, 150.0, 200.0],
        initial_cash=100_000.0,
        drifts=[0.0001, 0.0001, 0.0001],
        volatilities=[0.01, 0.01, 0.01],
        correlation_matrix=np.eye(NUM_ASSETS, dtype=np.float64),
        regime=RegimeConfig(),
    )
    agent_configs = [
        AgentConfig(
            agent_type=AgentType.MARKET_MAKER,
            count=2,
            aggressiveness=1.0,
            params=MarketMakerParams(kappa=1.5),
        ),
        AgentConfig(
            agent_type=AgentType.MOMENTUM,
            count=2,
            aggressiveness=1.0,
            params=MomentumParams(),
        ),
        AgentConfig(
            agent_type=AgentType.NOISE,
            count=1,
            aggressiveness=1.0,
            params=NoiseParams(),
        ),
    ]
    return VectorizedMarketEnv(
        batch_size=BATCH_SIZE,
        market_config=market_config,
        agent_configs=agent_configs,
        trained_zoo_networks=None,
        device=torch.device("cpu"),
        seed=ENV_SEED,
    )


# Static index buffers (built once at __init__, never mutated). Excluded
# from snapshots so the refactor can add them without tripping the golden.
_STATIC_BUFFER_ATTRS: frozenset[str] = frozenset({
    "_all_agent_indices",
})


def _snapshot_tensors(obj: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    """Programmatically capture all torch.Tensor attributes one level deep.

    Filters static buffers (set in __init__, never mutated) so adding
    cache tensors doesn't invalidate the golden reference.
    """
    out: dict[str, torch.Tensor] = {}
    for name, val in vars(obj).items():
        if name in _STATIC_BUFFER_ATTRS:
            continue
        key = f"{prefix}{name}"
        if isinstance(val, torch.Tensor):
            out[key] = val.detach().clone().cpu()
    return out


def _snapshot_env(env: VectorizedMarketEnv) -> dict[str, Any]:
    """Full mutable-state snapshot — env + price_process + order_book."""
    snap: dict[str, Any] = {}
    snap.update(_snapshot_tensors(env, prefix="env."))
    snap.update(_snapshot_tensors(env.price_process, prefix="pp."))
    snap.update(_snapshot_tensors(env.order_book, prefix="ob."))
    # Non-tensor scalars that gate control flow.
    snap["_step_count"] = env.step_count
    snap["_pp_step_count"] = env.price_process.step_count
    return snap


def _run_trajectory(env: VectorizedMarketEnv) -> list[dict[str, Any]]:
    """Reset env, run NUM_STEPS with cycling deterministic student weights."""
    torch.manual_seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)

    env.reset()
    snapshots: list[dict[str, Any]] = [_snapshot_env(env)]
    for step_idx in range(NUM_STEPS):
        # Cycle weights — exercise buy (even) / sell (odd).
        if step_idx % 2 == 0:
            w = torch.full(
                (BATCH_SIZE, NUM_ASSETS + 1), 1.0 / (NUM_ASSETS + 1),
                dtype=torch.float32,
            )
        else:
            w = torch.zeros(BATCH_SIZE, NUM_ASSETS + 1, dtype=torch.float32)
            w[:, -1] = 1.0
        env.step(w)
        snapshots.append(_snapshot_env(env))
    return snapshots


def _assert_snapshots_equal(
    a: list[dict[str, Any]], b: list[dict[str, Any]], atol: float = 0.0,
) -> None:
    """Bit-exact compare two trajectories. atol=0 forces exact match."""
    assert len(a) == len(b), f"trajectory length {len(a)} vs {len(b)}"
    for step_idx, (sa, sb) in enumerate(zip(a, b)):
        assert set(sa.keys()) == set(sb.keys()), (
            f"step {step_idx} keys differ: "
            f"only_a={set(sa)-set(sb)} only_b={set(sb)-set(sa)}"
        )
        for k in sa:
            va, vb = sa[k], sb[k]
            if isinstance(va, torch.Tensor):
                if atol == 0.0:
                    assert torch.equal(va, vb), (
                        f"step {step_idx} key {k}: tensor mismatch "
                        f"max_abs_diff={(va - vb).abs().max().item()}"
                    )
                else:
                    assert torch.allclose(va, vb, atol=atol), (
                        f"step {step_idx} key {k}: tensor drift > {atol}"
                    )
            else:
                assert va == vb, f"step {step_idx} key {k}: {va} != {vb}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_single_run_self_reproducible() -> None:
    """Same seed → same trajectory. Proves no hidden non-determinism.

    Required invariant before refactor — without this, bit-exact pre/post
    comparison is meaningless. Failure means a sub-call pulls from an
    unseeded RNG source.
    """
    traj_a = _run_trajectory(_build_env())
    traj_b = _run_trajectory(_build_env())
    _assert_snapshots_equal(traj_a, traj_b, atol=0.0)


def test_matches_golden() -> None:
    """Assert current trajectory matches saved golden reference.

    On first run (no golden present) this test writes the golden and skips.
    On subsequent runs any drift fails the test. Refactor gates here.
    """
    traj = _run_trajectory(_build_env())
    if not GOLDEN_PATH.exists():
        torch.save(traj, GOLDEN_PATH)
        pytest.skip(f"wrote golden at {GOLDEN_PATH} — re-run to verify")
    golden = torch.load(GOLDEN_PATH, weights_only=False)
    _assert_snapshots_equal(traj, golden, atol=0.0)


if __name__ == "__main__":
    traj_a = _run_trajectory(_build_env())
    traj_b = _run_trajectory(_build_env())
    _assert_snapshots_equal(traj_a, traj_b, atol=0.0)
    print(f"OK — {NUM_STEPS} steps, {len(traj_a[0])} state fields captured")
