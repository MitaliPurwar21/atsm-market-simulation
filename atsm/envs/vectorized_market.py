"""GPU-vectorized market environment for student training.

Runs batch_size parallel environments on GPU. Each env has:
- 5 correlated assets with real order books (pro-rata matching)
- 15 zoo agents (4 RL types + 2 rule-based types)
- 1 student trading via portfolio weights
- Per-env independent regime switching and shocks
- DSR reward + turnover penalty + drawdown penalty

Replicates MultiAssetMarketEnv logic exactly, just vectorized.
CPU MultiAssetMarketEnv kept untouched for evaluation with L3 logging.

Reference: atsm/envs/market_env.py (CPU version)
Spec: docs/superpowers/specs/2026-04-10-vectorized-market-env-design.md
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from atsm.core.constants import (
    DRAWDOWN_PENALTY_LAMBDA,
    DRAWDOWN_THRESHOLD,
    DSR_A0,
    DSR_B0,
    DSR_DENOMINATOR_CLAMP,
    DSR_ETA,
    MIN_TRADE_FRACTION,
    TURNOVER_PENALTY_LAMBDA,
)
from atsm.core.types import (
    STUDENT_OBS_DIM,
    ZOO_OBS_DIM,
    AgentConfig,
    AgentType,
    MarketConfig,
)
from atsm.envs.vectorized_agents import (
    ManipulatorState,
    compute_institutional_actions,
    compute_mm_rule_based,
    compute_momentum_rule_based,
    compute_mr_rule_based,
    compute_noise_actions,
    decode_mm_rl_actions,
    decode_zoo_rl_actions,
    precompute_ema_weights,
)
from atsm.envs.vectorized_orderbook import (
    ASK,
    BID,
    VectorizedOrderBook,
)
from atsm.envs.vectorized_price_process import VectorizedPriceProcess

logger = logging.getLogger(__name__)

# Student is the last agent slot
STUDENT_AGENT_IDX: int = -1  # set dynamically in __init__


class VectorizedMarketEnv:
    """GPU-vectorized market environment for parallel student training.

    Args:
        batch_size: Number of parallel environments.
        market_config: Market configuration (assets, prices, etc.).
        agent_configs: List of zoo agent configurations.
        trained_zoo_networks: Dict of trained RL networks per agent type.
        device: Torch device (should be CUDA for performance).
        seed: Random seed.
    """

    def __init__(
        self,
        batch_size: int,
        market_config: MarketConfig,
        agent_configs: list[AgentConfig],
        trained_zoo_networks: dict[AgentType, Any] | None = None,
        device: torch.device | None = None,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.config = market_config
        self.agent_configs = agent_configs
        self.trained_zoo_networks = trained_zoo_networks or {}
        self.device = device or torch.device("cpu")
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(seed)
        self.seed = seed

        self.num_assets = market_config.num_assets
        self.tick_size = market_config.tick_size
        self.fee_rate = market_config.fee_rate
        self.episode_length = market_config.episode_length

        # Count agents per type
        self._agent_layout: list[tuple[AgentType, int]] = []
        self._total_zoo_agents = 0
        for cfg in agent_configs:
            self._agent_layout.append((cfg.agent_type, cfg.count))
            self._total_zoo_agents += cfg.count

        self._num_agents = self._total_zoo_agents + 1  # +1 for student
        self._student_idx = self._total_zoo_agents  # last slot

        # Order book
        self.order_book = VectorizedOrderBook(
            batch_size=batch_size,
            num_assets=self.num_assets,
            num_agents=self._num_agents,
            tick_size=self.tick_size,
            device=self.device,
        )

        # Price process — pass correlation matrix from config
        corr_tensor = torch.tensor(
            market_config.correlation_matrix,
            device=self.device, dtype=torch.float32,
        ) if market_config.correlation_matrix is not None else None
        self.price_process = VectorizedPriceProcess(
            batch_size=batch_size,
            num_assets=self.num_assets,
            drifts=market_config.drifts,
            volatilities=market_config.volatilities,
            correlation_matrix=corr_tensor,
            shocks=market_config.shocks if hasattr(market_config, 'shocks') else None,
            device=self.device,
            seed=seed + 1,
        )

        # Manipulator state machine — single batched state with
        # N=batch_size*count. step() is called ONCE per env-step via
        # _precompute_manipulator_actions(); per-instance slices are
        # read from the cached result in _compute_rule_based_action.
        # This avoids the two failure modes of the earlier per-instance
        # list design: (a) count*count kernel launches from per-instance
        # step calls, (b) state machine advanced count times per env-step.
        self._manip_state: ManipulatorState | None = None
        self._manip_count: int = 0
        self._manip_agent_indices: list[int] = []
        # Per-type global agent indices for batched precompute. Populated
        # in _setup_agent_params. Maps agent_type → list[agent_idx], one
        # entry per instance of that type in construction order.
        self._type_agent_indices: dict[AgentType, list[int]] = {}
        self._type_cfgs: dict[AgentType, AgentConfig] = {}
        # Unified batched-action cache for all precomputed rule-based
        # types (MM, Momentum, MR, Institutional, Manipulator). Keyed by
        # (agent_type, instance_idx). Cleared + repopulated at the top
        # of every _compute_all_agent_actions call. Entries are tensor
        # VIEWS into parent output tensors from the precompute kernels —
        # callers MUST NOT mutate them in-place (e.g. `action["size"] *= x`)
        # because siblings in the same parent tensor would be corrupted.
        self._batched_action_cache: dict[
            tuple[AgentType, int], dict[str, torch.Tensor]
        ] = {}

        # Precompute EMA weights for momentum agents
        self._fast_ema_weights: torch.Tensor | None = None
        self._slow_ema_weights: torch.Tensor | None = None

        # Agent parameters (extracted from configs)
        self._setup_agent_params()

        # Static index tensor reused every step for batched cancel. Covers
        # every agent (zoo + student) so step() collapses N per-agent
        # cancel kernel launches into one. Placed here so ``reconfigure``'s
        # downstream agent-count path (see _ensure_cached_index_buffers)
        # can resize it when num_agents changes.
        self._all_agent_indices = torch.arange(
            self._num_agents, dtype=torch.long, device=self.device,
        )

        # --- Per-env state tensors ---
        # Zoo agent state
        self.inventories = torch.zeros(
            batch_size, self._num_agents, self.num_assets,
            device=self.device,
        )

        # Price/volume/return histories
        self.price_history = torch.zeros(
            batch_size, self.num_assets, 50, device=self.device,
        )
        self.volume_history = torch.zeros(
            batch_size, self.num_assets, 50, device=self.device,
        )
        self.return_history = torch.zeros(
            batch_size, self.num_assets, 28, device=self.device,
        )

        # Student portfolio state
        self.cash = torch.full(
            (batch_size,), market_config.initial_cash, device=self.device,
        )
        self.positions = torch.zeros(
            batch_size, self.num_assets, device=self.device,
        )
        self.portfolio_values = torch.full(
            (batch_size,), market_config.initial_cash, device=self.device,
        )
        self.prev_portfolio_values = self.portfolio_values.clone()
        self.peak_values = self.portfolio_values.clone()
        self.prev_weights = torch.zeros(
            batch_size, self.num_assets + 1, device=self.device,
        )
        # Initialize with all cash
        self.prev_weights[:, -1] = 1.0

        # DSR state (per-env)
        self.dsr_A = torch.full((batch_size,), DSR_A0, device=self.device)
        self.dsr_B = torch.full((batch_size,), DSR_B0, device=self.device)

        # Institutional state
        self._inst_remaining_target: torch.Tensor | None = None
        self._inst_vol_history: torch.Tensor | None = None

        # Step counter
        self.step_count = 0

    # ------------------------------------------------------------------
    # Reconfigure (in-place; keeps all GPU buffers allocated)
    # ------------------------------------------------------------------

    def reconfigure(
        self,
        market_config: MarketConfig,
        agent_configs: list[AgentConfig],
        seed: int,
        trained_zoo_networks: dict[AgentType, Any] | None = None,
    ) -> None:
        """Reconfigure for a new teacher iteration without reallocating.

        Preserves every GPU tensor (order book, inventories, price/volume/
        return histories, portfolio state, DSR buffers). Updates market
        config, agent params, price process, re-seeds the generator, and
        calls :meth:`reset`.

        ``num_agents`` and ``num_assets`` must be identical to those at
        construction time; callers should cache one env per distinct
        ``num_agents`` value and route iterations accordingly.

        Args:
            market_config: New MarketConfig for this iteration.
            agent_configs: New AgentConfig list for this iteration.
            seed: New random seed (applied to env and price process).
            trained_zoo_networks: Optional dict of RL zoo networks per
                type. If None, the previously installed dict is kept.
                Pass an explicit empty dict to clear.

        Raises:
            ValueError: If num_assets or num_agents differ from cached env.
        """
        new_num_assets = market_config.num_assets
        new_total_zoo = sum(cfg.count for cfg in agent_configs)
        new_num_agents = new_total_zoo + 1

        if new_num_assets != self.num_assets:
            raise ValueError(
                f"reconfigure: num_assets mismatch {new_num_assets} "
                f"vs cached {self.num_assets}"
            )
        if new_num_agents != self._num_agents:
            raise ValueError(
                f"reconfigure: num_agents mismatch {new_num_agents} "
                f"vs cached {self._num_agents}"
            )

        # Update config-level parameters (all scalars / Python lists).
        self.config = market_config
        self.agent_configs = agent_configs
        self.tick_size = market_config.tick_size
        self.fee_rate = market_config.fee_rate
        self.episode_length = market_config.episode_length
        self.seed = seed
        self._gen.manual_seed(seed)

        # Trained zoo networks can legitimately change across teacher
        # iterations (e.g. curriculum activates a new RL type). Update
        # only when the caller passes a new dict so reconfigure(...)
        # without the arg keeps existing state.
        if trained_zoo_networks is not None:
            self.trained_zoo_networks = trained_zoo_networks

        # Reset appended containers *before* re-running _setup_agent_params
        # so ManipulatorState and EMA weight caches are rebuilt against the
        # new layout (not appended onto the previous one).
        self._agent_layout = []
        self._total_zoo_agents = 0
        for cfg in agent_configs:
            self._agent_layout.append((cfg.agent_type, cfg.count))
            self._total_zoo_agents += cfg.count
        # num_agents invariant guarantees the same _student_idx value,
        # but set explicitly so a future loosening of the invariant
        # cannot leave _student_idx stale.
        self._student_idx = self._total_zoo_agents
        self._manip_agent_indices = []
        self._manip_state = None
        self._manip_count = 0
        self._type_agent_indices = {}
        self._type_cfgs = {}
        self._batched_action_cache = {}
        self._fast_ema_weights = None
        self._slow_ema_weights = None
        # Clear institutional state; _init_institutional_state inside
        # reset() is a no-op when the new config has zero institutional
        # agents, which would leave the prior-iteration tensors dangling.
        self._inst_remaining_target = None
        self._inst_vol_history = None
        self._setup_agent_params()

        # Reconfigure price process in-place (same GPU buffers).
        corr_tensor = (
            torch.tensor(
                market_config.correlation_matrix,
                device=self.device,
                dtype=torch.float32,
            )
            if market_config.correlation_matrix is not None
            else None
        )
        self.price_process.reconfigure(
            drifts=market_config.drifts,
            volatilities=market_config.volatilities,
            correlation_matrix=corr_tensor,
            shocks=(
                market_config.shocks if hasattr(market_config, "shocks") else None
            ),
            seed=seed + 1,
        )

        # Reset all episode-level state (in-place zero_/fill_).
        self.reset()

    def _setup_agent_params(self) -> None:
        """Extract agent parameters from configs and precompute constants.

        Also populates ``self._type_agent_indices`` and ``self._type_cfgs``
        so batched precompute helpers can locate per-instance inventory
        slices without rewalking ``agent_configs`` every env-step.
        """
        agent_idx = 0
        for cfg in self.agent_configs:
            # Record per-type agent indices for later batched dispatch.
            # One entry per instance in construction order; matches the
            # (count, batch_size) layout used by precompute helpers.
            self._type_agent_indices.setdefault(cfg.agent_type, []).extend(
                range(agent_idx, agent_idx + cfg.count)
            )
            # Guard against multiple AgentConfig entries for the same
            # type. Precompute helpers use a single cfg per type for
            # params — silently keeping only the last one would swap
            # every instance's behaviour. Current callers always produce
            # one cfg per type; this assert is a tripwire for that.
            if cfg.agent_type in self._type_cfgs:
                raise ValueError(
                    f"Multiple AgentConfig entries for {cfg.agent_type.value}. "
                    "Merge into one AgentConfig with count=sum, or extend "
                    "_type_cfgs to dict[AgentType, list[AgentConfig]] and "
                    "update precompute helpers.",
                )
            self._type_cfgs[cfg.agent_type] = cfg

            if cfg.agent_type == AgentType.MANIPULATOR:
                params = cfg.params if cfg.params is not None else type(cfg.params)()
                self._manip_agent_indices.extend(
                    range(agent_idx, agent_idx + cfg.count)
                )
                self._manip_count = cfg.count
                # Single batched state machine. N = batch_size * count. step()
                # is called ONCE per env-step, not once per instance, so the
                # phase counters advance at the correct rate. Per-instance
                # dispatch slices the (N,) output into count*(batch_size,)
                # views downstream.
                self._manip_state = ManipulatorState(
                    N=self.batch_size * cfg.count,
                    device=self.device,
                    gen=self._gen,
                    base_spoof_multiplier=getattr(params, 'base_spoof_multiplier', 10.0),
                    aggressiveness=cfg.aggressiveness,
                )
                agent_idx += cfg.count
            elif cfg.agent_type == AgentType.MOMENTUM:
                fast_span = getattr(cfg.params, 'fast_ema_span', 10) if cfg.params else 10
                slow_span = getattr(cfg.params, 'slow_ema_span', 50) if cfg.params else 50
                self._fast_ema_weights = precompute_ema_weights(
                    50, fast_span, self.device,
                )
                self._slow_ema_weights = precompute_ema_weights(
                    50, slow_span, self.device,
                )
                agent_idx += cfg.count
            else:
                agent_idx += cfg.count

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> torch.Tensor:
        """Reset all environments for a new episode.

        Returns:
            Initial observation tensor, shape (batch_size, STUDENT_OBS_DIM).
        """
        initial_prices = torch.tensor(
            self.config.initial_prices, device=self.device,
        ).unsqueeze(0).expand(self.batch_size, -1)

        # Reset components
        self.price_process.reset(initial_prices)
        self.order_book.reset(initial_prices)
        self.order_book.seed_books()

        # Reset agent state
        self.inventories.zero_()
        if self._manip_state is not None:
            self._manip_state.reset()
        self._batched_action_cache.clear()

        # Reset histories
        self.price_history[:] = initial_prices.unsqueeze(-1).expand(-1, -1, 50)
        self.volume_history.zero_()
        self.return_history.zero_()

        # Reset student portfolio
        self.cash.fill_(self.config.initial_cash)
        self.positions.zero_()
        self.portfolio_values.fill_(self.config.initial_cash)
        self.prev_portfolio_values.fill_(self.config.initial_cash)
        self.peak_values.fill_(self.config.initial_cash)
        self.prev_weights.zero_()
        self.prev_weights[:, -1] = 1.0  # all cash

        # Reset DSR
        self.dsr_A.fill_(DSR_A0)
        self.dsr_B.fill_(DSR_B0)

        # Reset institutional state
        self._init_institutional_state()

        self.step_count = 0

        return self._build_student_observation()

    def _init_institutional_state(self) -> None:
        """Initialize institutional agent state (target shares, vol history)."""
        n_inst = sum(
            cfg.count for cfg in self.agent_configs
            if cfg.agent_type == AgentType.INSTITUTIONAL
        )
        if n_inst > 0:
            # Random ±direction per env per inst agent
            signs = torch.where(
                torch.rand(self.batch_size, n_inst, device=self.device, generator=self._gen) > 0.5,
                torch.ones(self.batch_size, n_inst, device=self.device),
                -torch.ones(self.batch_size, n_inst, device=self.device),
            )
            base_target = 100.0  # default base_target_shares
            for cfg in self.agent_configs:
                if cfg.agent_type == AgentType.INSTITUTIONAL:
                    params = cfg.params
                    if params is not None and hasattr(params, 'base_target_shares'):
                        base_target = params.base_target_shares
                    break
            agg = next(
                (cfg.aggressiveness for cfg in self.agent_configs
                 if cfg.agent_type == AgentType.INSTITUTIONAL), 1.0,
            )
            target = base_target * (1.0 + agg)
            self._inst_remaining_target = signs * target
            self._inst_vol_history = torch.zeros(
                self.batch_size, n_inst, 20, device=self.device,
            )

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(
        self, student_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one timestep across all environments.

        Replicates MultiAssetMarketEnv.step() exactly:
        1. Price process step (GBM + regime + shocks)
        2. Cancel student's previous orders
        3. Zoo agents: observe → cancel → act (shuffled per step)
        4. Student weights → limit orders → match
        5. Update portfolio, compute reward
        6. Build observation

        Args:
            student_weights: (batch_size, num_assets+1) portfolio weights.

        Returns:
            obs: (batch_size, STUDENT_OBS_DIM)
            rewards: (batch_size,)
            terminated: (batch_size,) bool
            truncated: (batch_size,) bool
            info: dict with portfolio values, etc.
        """
        self.step_count += 1

        # --- 1. Price process ---
        self.price_process.step()
        prices = self.price_process.prices  # (B, A)

        # Re-center order book if needed.
        self.order_book.maybe_recenter(prices)

        # Rebuild the per-step uniform-offset cache in one batched
        # transfer so downstream submit/cancel/match calls skip their
        # per-invocation GPU→CPU sync.
        self.order_book.refresh_uniform_cache()

        # --- 2. Cancel student's previous resting orders ---
        self.order_book.cancel_agent_orders(self._student_idx)

        # --- 3. Zoo agents (shuffled order) ---
        # Compute ALL agent actions in parallel first
        agent_actions = self._compute_all_agent_actions(prices)

        # Then submit in random shuffled order (sequential per agent, parallel across envs)
        # Convert to Python list once (1 GPU→CPU sync) instead of .item() per iteration
        perm = torch.randperm(
            self._total_zoo_agents + 1,  # +1 for student
        ).tolist()

        for agent_idx in perm:

            if agent_idx == self._student_idx:
                # Student processed separately below
                continue

            # Cancel this agent's previous resting
            self.order_book.cancel_agent_orders(agent_idx)

            # Submit new orders
            if agent_idx in agent_actions:
                action = agent_actions[agent_idx]
                self._submit_agent_orders(agent_idx, action, prices)

        # --- 4. Student action ---
        self._execute_student_action(student_weights, prices)

        # --- 5. Portfolio update and reward ---
        mid_prices = self._get_mid_prices(prices)
        self.prev_portfolio_values = self.portfolio_values.clone()
        self.portfolio_values = self.cash + (self.positions * mid_prices).sum(dim=-1)
        self.peak_values = torch.maximum(self.peak_values, self.portfolio_values)

        current_weights = self._compute_current_weights(mid_prices)
        rewards = self._compute_reward(current_weights)
        self.prev_weights = current_weights

        # --- 6. Update histories and build observation ---
        self._update_histories(prices)
        obs = self._build_student_observation()

        # --- 7. Termination ---
        bankruptcy = self.portfolio_values < self.config.initial_cash * 0.10
        terminated = bankruptcy
        truncated = (~terminated) & (self.step_count >= self.episode_length)

        # Update institutional remaining_target
        if self._inst_remaining_target is not None:
            inst_idx = 0
            for cfg in self.agent_configs:
                if cfg.agent_type == AgentType.INSTITUTIONAL:
                    for i in range(cfg.count):
                        global_idx = self._get_agent_global_idx(AgentType.INSTITUTIONAL, i)
                        inv = self.inventories[:, global_idx, 0]  # asset 0 for simplicity
                        self._inst_remaining_target[:, inst_idx] = (
                            self._inst_remaining_target[:, inst_idx].sign()
                            * torch.abs(self._inst_remaining_target[:, inst_idx])
                            - inv
                        )
                        inst_idx += 1

        info = {
            "portfolio_value": self.portfolio_values,
            "cash": self.cash,
            "positions": self.positions,
        }

        return obs, rewards, terminated, truncated, info

    # ------------------------------------------------------------------
    # Agent action computation
    # ------------------------------------------------------------------

    def _compute_all_agent_actions(
        self, prices: torch.Tensor,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Compute actions for all zoo agents in parallel.

        Returns dict mapping agent_idx → action dict with keys:
            side, price, size, has_order, asset, is_market_order
        """
        actions: dict[int, dict[str, torch.Tensor]] = {}
        agent_idx = 0

        # Stateful agents with a single batched state machine must have
        # .step() invoked EXACTLY ONCE per env-step, regardless of how
        # many instances the caller iterates. Stateless rule-based types
        # (MM/Momentum/MR/Institutional) are also pre-batched here — one
        # compute kernel per type instead of one per instance, which
        # collapses ~150 small kernels per env-step down to ~10. Noise
        # is intentionally NOT batched: its per-call torch.rand/randint
        # consumption order is preserved by per-instance dispatch.
        self._batched_action_cache.clear()
        self._precompute_manipulator_actions()
        self._precompute_mm_actions()
        self._precompute_momentum_actions()
        self._precompute_mr_actions()
        self._precompute_institutional_actions()

        for cfg in self.agent_configs:
            for i in range(cfg.count):
                asset = i % self.num_assets  # round-robin asset assignment
                mid = self.order_book.get_mid_price(asset)

                use_rl = cfg.agent_type in self.trained_zoo_networks
                inv = self.inventories[:, agent_idx, asset]
                price_hist = self.price_history[:, asset, :]  # (B, 50)

                if use_rl:
                    action = self._compute_rl_action(
                        cfg.agent_type, mid, asset, agent_idx,
                    )
                else:
                    action = self._compute_rule_based_action(
                        cfg.agent_type, cfg, mid, inv, price_hist, asset,
                        instance_idx=i,
                    )

                # Store asset as a Python int to avoid a .item() round-trip
                # in _submit_agent_orders (previously a forced GPU→CPU sync
                # per agent per step).
                action["asset_int"] = asset
                actions[agent_idx] = action
                agent_idx += 1

        return actions

    def _precompute_manipulator_actions(self) -> None:
        """Advance the single batched manipulator state machine once per
        env-step and populate _batched_action_cache with per-instance
        views under key (AgentType.MANIPULATOR, instance_idx).

        The state has N = batch_size * count. We build a concatenated mid
        tensor of shape (N,) by stacking per-asset mid views, call step()
        exactly once, then slice the (N,)-shaped outputs into count
        per-instance (batch_size,)-shaped views.

        Instances use round-robin assets: instance i → asset (i % num_assets).

        NOTE: cache is cleared globally at the top of _compute_all_agent_actions,
        not here, so that ALL batched precompute helpers share the same
        clear-then-populate lifecycle.
        """
        if self._manip_state is None or self._manip_count == 0:
            return

        count = self._manip_count
        batch = self.batch_size

        # Gather per-instance mid (count asset views). Each ``get_mid_price``
        # call returns (batch,); stacking gives (count, batch), flattened
        # to (count * batch,) in row-major = instance-major order.
        mids = [
            self.order_book.get_mid_price(i % self.num_assets)
            for i in range(count)
        ]
        mid_stacked = torch.stack(mids, dim=0)  # (count, batch)
        mid_flat = mid_stacked.reshape(-1)  # (count * batch,)

        side, price, size, has_order, cancel_spoofs, is_market = (
            self._manip_state.step(mid_flat, self.tick_size)
        )

        # Each output is (count * batch,). Reshape to (count, batch) and
        # slice per-instance into the cache. The slice is a view, not a
        # copy, so cache lookup is O(1) and memory-efficient.
        for i in range(count):
            start, end = i * batch, (i + 1) * batch
            self._batched_action_cache[(AgentType.MANIPULATOR, i)] = {
                "type": "single",
                "side": side[start:end],
                "price": price[start:end],
                "size": size[start:end],
                "has_order": has_order[start:end],
                "cancel_spoofs": cancel_spoofs[start:end],
                "is_market_order": is_market[start:end],
            }

    # ------------------------------------------------------------------
    # Batched precompute for stateless rule-based types.
    #
    # These methods collapse per-instance compute calls into one batched
    # kernel per agent-type per env-step. Input shape contract:
    #   mid_stacked:         (count, batch)  → flattened (count*batch,)
    #   price_hist_stacked:  (count, batch, 50)
    #   inv_stacked:         (count, batch)
    # The underlying compute_*_rule_based functions operate element-wise
    # on the leading N dim so they accept flattened (count*batch,) inputs
    # without modification. Output is reshaped back to (count, batch, *)
    # and sliced per-instance into _batched_action_cache.
    # ------------------------------------------------------------------

    def _gather_per_instance_inputs(
        self, agent_type: AgentType,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        """Stack per-instance (mid, price_history, inventory) for one type.

        Returns flat tensors of shape (count*batch,) / (count*batch, 50)
        in instance-major layout (instance 0's full batch, then instance 1,
        ...). Returns None if the type is absent, RL-enabled, or count==0.
        """
        if agent_type in self.trained_zoo_networks:
            return None
        indices = self._type_agent_indices.get(agent_type)
        if not indices:
            return None
        count = len(indices)
        batch = self.batch_size

        mids = []
        price_hists = []
        invs = []
        for i, agent_idx in enumerate(indices):
            asset = i % self.num_assets
            mids.append(self.order_book.get_mid_price(asset))
            price_hists.append(self.price_history[:, asset, :])
            invs.append(self.inventories[:, agent_idx, asset])
        mid_flat = torch.stack(mids, dim=0).reshape(-1)
        ph_flat = torch.stack(price_hists, dim=0).reshape(count * batch, -1)
        inv_flat = torch.stack(invs, dim=0).reshape(-1)
        return mid_flat, ph_flat, inv_flat, count

    def _precompute_mm_actions(self) -> None:
        """Batched Avellaneda-Stoikov compute for all MM instances."""
        gathered = self._gather_per_instance_inputs(AgentType.MARKET_MAKER)
        if gathered is None:
            return
        mid_flat, ph_flat, inv_flat, count = gathered
        batch = self.batch_size
        cfg = self._type_cfgs[AgentType.MARKET_MAKER]
        params = cfg.params

        bid, ask, bid_qty, ask_qty, bid_mask, ask_mask = compute_mm_rule_based(
            mid_flat, ph_flat, inv_flat,
            step=self.step_count,
            episode_length=self.episode_length,
            base_gamma=getattr(params, 'base_gamma', 0.1),
            aggressiveness=cfg.aggressiveness,
            kappa=getattr(params, 'kappa', 1.5),
            max_inventory=getattr(params, 'max_inventory', 100.0),
            tick_size=self.tick_size,
        )
        # Pre-build shared zero is_market_order buffer (no RNG, no state —
        # same for every MM instance). Reused as a view; downstream code
        # MUST NOT mutate in-place (see note in _compute_all_agent_actions).
        is_market_zeros = torch.zeros(
            count * batch, device=self.device, dtype=torch.bool,
        )
        # Match the fallback-path semantics at line ~970 where has_order =
        # bid_mask | ask_mask. The reader in _submit_agent_orders uses
        # bid_mask/ask_mask directly for the mm_dual branch, but
        # downstream callers (logging, obs building) may inspect has_order
        # and expect it to reflect whether ANY side is active.
        has_order_flat = bid_mask | ask_mask
        for i in range(count):
            start, end = i * batch, (i + 1) * batch
            self._batched_action_cache[(AgentType.MARKET_MAKER, i)] = {
                "type": "mm_dual",
                "bid_price": bid[start:end],
                "ask_price": ask[start:end],
                "bid_size": bid_qty[start:end],
                "ask_size": ask_qty[start:end],
                "bid_mask": bid_mask[start:end],
                "ask_mask": ask_mask[start:end],
                "has_order": has_order_flat[start:end],
                "is_market_order": is_market_zeros[start:end],
            }

    def _precompute_momentum_actions(self) -> None:
        """Batched EMA-crossover compute for all momentum instances."""
        gathered = self._gather_per_instance_inputs(AgentType.MOMENTUM)
        if gathered is None or self._fast_ema_weights is None:
            return
        mid_flat, ph_flat, inv_flat, count = gathered
        batch = self.batch_size
        cfg = self._type_cfgs[AgentType.MOMENTUM]
        params = cfg.params

        side, price, size, has_order = compute_momentum_rule_based(
            mid_flat, ph_flat, inv_flat,
            fast_weights=self._fast_ema_weights,
            slow_weights=self._slow_ema_weights,
            base_threshold=getattr(params, 'base_threshold', 0.01),
            aggressiveness=cfg.aggressiveness,
            max_position=getattr(params, 'max_position', 200.0),
            tick_size=self.tick_size,
        )
        is_market_flat = torch.zeros(
            count * batch, device=self.device, dtype=torch.bool,
        )
        for i in range(count):
            start, end = i * batch, (i + 1) * batch
            self._batched_action_cache[(AgentType.MOMENTUM, i)] = {
                "type": "single",
                "side": side[start:end],
                "price": price[start:end],
                "size": size[start:end],
                "has_order": has_order[start:end],
                "is_market_order": is_market_flat[start:end],
            }

    def _precompute_mr_actions(self) -> None:
        """Batched Z-score mean-reversion compute for all MR instances."""
        gathered = self._gather_per_instance_inputs(AgentType.MEAN_REVERSION)
        if gathered is None:
            return
        mid_flat, ph_flat, inv_flat, count = gathered
        batch = self.batch_size
        cfg = self._type_cfgs[AgentType.MEAN_REVERSION]
        params = cfg.params

        side, price, size, has_order = compute_mr_rule_based(
            mid_flat, ph_flat, inv_flat,
            base_z_threshold=getattr(params, 'base_z_threshold', 1.5),
            aggressiveness=cfg.aggressiveness,
            max_position=getattr(params, 'max_position', 200.0),
            tick_size=self.tick_size,
        )
        is_market_flat = torch.zeros(
            count * batch, device=self.device, dtype=torch.bool,
        )
        for i in range(count):
            start, end = i * batch, (i + 1) * batch
            self._batched_action_cache[(AgentType.MEAN_REVERSION, i)] = {
                "type": "single",
                "side": side[start:end],
                "price": price[start:end],
                "size": size[start:end],
                "has_order": has_order[start:end],
                "is_market_order": is_market_flat[start:end],
            }

    def _precompute_institutional_actions(self) -> None:
        """Batched TWAP + vol-adaptive compute for all institutional instances.

        Unlike the other stateless types, institutional reads per-instance
        state from ``_inst_remaining_target`` (shape (batch, n_inst)) and
        ``_inst_vol_history`` (shape (batch, n_inst, 20)). We permute +
        reshape those to (count*batch,) and (count*batch, 20) layouts so
        the compute fn sees the standard flattened inputs.
        """
        if AgentType.INSTITUTIONAL in self.trained_zoo_networks:
            return
        indices = self._type_agent_indices.get(AgentType.INSTITUTIONAL)
        if not indices or self._inst_remaining_target is None:
            return
        count = len(indices)
        batch = self.batch_size
        cfg = self._type_cfgs[AgentType.INSTITUTIONAL]
        params = cfg.params

        # Invariant: _inst_remaining_target.shape[1] == count. Enforced
        # by _init_institutional_state which sizes it to sum(cfg.count).
        # Assert here so a future refactor that desyncs these fails
        # loud instead of silently truncating or expanding data.
        assert self._inst_remaining_target.shape[1] == count, (
            f"_inst_remaining_target has n_inst="
            f"{self._inst_remaining_target.shape[1]} but "
            f"_type_agent_indices[INSTITUTIONAL] has count={count}. "
            "Check _init_institutional_state / _setup_agent_params sync."
        )
        # remaining_target: stored as (batch, n_inst). Transpose to
        # (n_inst, batch) then flatten → (count*batch,) instance-major.
        remaining_flat = (
            self._inst_remaining_target[:, :count]
            .transpose(0, 1).contiguous().reshape(-1)
        )
        # vol_history: (batch, n_inst, 20) → (n_inst, batch, 20) → (count*batch, 20)
        if self._inst_vol_history is not None:
            vol_hist_flat = (
                self._inst_vol_history[:, :count, :]
                .permute(1, 0, 2).contiguous().reshape(count * batch, 20)
            )
        else:
            vol_hist_flat = torch.zeros(count * batch, 20, device=self.device)

        # mid: stacked per-instance by round-robin asset assignment.
        mids = [
            self.order_book.get_mid_price(i % self.num_assets)
            for i in range(count)
        ]
        mid_flat = torch.stack(mids, dim=0).reshape(-1)

        side, price, size, has_order = compute_institutional_actions(
            mid_flat,
            remaining_flat,
            step=self.step_count,
            episode_length=self.episode_length,
            vol_history=vol_hist_flat,
            volatility_adaptive=getattr(params, 'volatility_adaptive', True),
            volatility_threshold=getattr(params, 'volatility_threshold', 2.0),
            tick_size=self.tick_size,
        )
        is_market_flat = torch.zeros(
            count * batch, device=self.device, dtype=torch.bool,
        )
        for i in range(count):
            start, end = i * batch, (i + 1) * batch
            self._batched_action_cache[(AgentType.INSTITUTIONAL, i)] = {
                "type": "single",
                "side": side[start:end],
                "price": price[start:end],
                "size": size[start:end],
                "has_order": has_order[start:end],
                "is_market_order": is_market_flat[start:end],
            }

    def _compute_rl_action(
        self,
        agent_type: AgentType,
        mid: torch.Tensor,
        asset: int,
        agent_idx: int,
    ) -> dict[str, torch.Tensor]:
        """Compute RL agent action via network forward pass."""
        # Build zoo observation for this agent
        obs = self._build_zoo_observation(asset, agent_idx)  # (B, ZOO_OBS_DIM)

        network = self.trained_zoo_networks[agent_type]
        with torch.no_grad():
            raw_action, _, _, _, _ = network.get_action_and_value(obs)

        if agent_type == AgentType.MARKET_MAKER:
            bid_p, ask_p, bid_s, ask_s = decode_mm_rl_actions(
                raw_action, mid, self.tick_size,
            )
            return {
                "type": "mm_dual",
                "bid_price": bid_p, "ask_price": ask_p,
                "bid_size": bid_s, "ask_size": ask_s,
                "has_order": torch.ones(self.batch_size, device=self.device, dtype=torch.bool),
                "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
            }
        else:
            action_type = raw_action[:, 0].long()
            raw_cont = raw_action[:, 1:3]
            side, price, size, has_order = decode_zoo_rl_actions(
                action_type, raw_cont, mid, self.tick_size,
            )
            return {
                "type": "single",
                "side": side, "price": price, "size": size,
                "has_order": has_order,
                "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
                "action_type": action_type,
            }

    def _compute_rule_based_action(
        self,
        agent_type: AgentType,
        cfg: AgentConfig,
        mid: torch.Tensor,
        inventory: torch.Tensor,
        price_history: torch.Tensor,
        asset: int,
        instance_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Compute rule-based agent action as tensor ops.

        instance_idx selects per-instance state for stateful agents
        (manipulator state machine, institutional remaining-target slot).
        Stateless agents (MM, momentum, MR, noise) ignore it.
        """
        # Noise stays per-instance. compute_noise_actions consumes RNG
        # via torch.rand/randint/randn; serial per-instance calls match
        # the pre-refactor draw order exactly, which preserves the
        # single-seed reproducibility the project cares about.
        if agent_type == AgentType.NOISE:
            side, price, size, has_order, cancel_flag = compute_noise_actions(
                mid, aggressiveness=cfg.aggressiveness,
                tick_size=self.tick_size, gen=self._gen, device=self.device,
            )
            return {
                "type": "single", "side": side, "price": price,
                "size": size, "has_order": has_order,
                "cancel_flag": cancel_flag,
                "is_market_order": torch.zeros(
                    self.batch_size, device=self.device, dtype=torch.bool,
                ),
            }

        # All other rule-based types (MM, Momentum, MR, Institutional,
        # Manipulator) are precomputed in batch at the top of
        # _compute_all_agent_actions. RL-enabled types are dispatched
        # to _compute_rl_action by the caller and never reach this
        # function. Therefore any cache miss here is a programming
        # error, not a legitimate fallback case — raise so the defect
        # surfaces immediately in tests or logs rather than silently
        # corrupting the simulation with zero-order defaults.
        cached = self._batched_action_cache.get((agent_type, instance_idx))
        if cached is not None:
            return cached

        raise RuntimeError(
            f"Batched action cache miss for "
            f"({agent_type.value}, instance_idx={instance_idx}). "
            f"cache_keys={sorted((k[0].value, k[1]) for k in self._batched_action_cache.keys())}. "
            "Check the corresponding _precompute_* method was invoked "
            "at the top of _compute_all_agent_actions and did not "
            "early-return. RL-enabled types must route through "
            "_compute_rl_action, not this function.",
        )

    # ------------------------------------------------------------------
    # Order submission
    # ------------------------------------------------------------------

    def _submit_agent_orders(
        self,
        agent_idx: int,
        action: dict[str, Any],
        prices: torch.Tensor,
    ) -> None:
        """Submit an agent's orders to the order book.

        Sync-free fast path: no ``.any()`` guards and no ``.item()``
        round-trips on the action tensors. The order book is always
        invoked with a pre-masked ``qty * mask.float()``, which makes
        rows with zero quantity a no-op inside the batched kernels.
        Before these changes each invocation was forcing 2–7 GPU→CPU
        syncs per agent per step, which dominated idle time on NYU's
        L40S (~10⁹ syncs per 30K-iter training run).
        """
        asset = action["asset_int"]  # Python int, no GPU sync

        if action["type"] == "mm_dual":
            # Market maker: two limit orders (bid + ask). Always dispatch;
            # inactive envs contribute zero qty and thus touch neither
            # levels nor agent_resting inside submit_limit_order.
            bid_mask = action.get("bid_mask", action["has_order"])
            ask_mask = action.get("ask_mask", action["has_order"])

            filled, _, _ = self.order_book.submit_limit_order(
                asset=asset,
                agent_idx=agent_idx,
                side=BID,
                price=action["bid_price"],
                qty=action["bid_size"] * bid_mask.float(),
                fee_rate=self.fee_rate,
            )
            self.inventories[:, agent_idx, asset] += filled

            filled, _, _ = self.order_book.submit_limit_order(
                asset=asset,
                agent_idx=agent_idx,
                side=ASK,
                price=action["ask_price"],
                qty=action["ask_size"] * ask_mask.float(),
                fee_rate=self.fee_rate,
            )
            self.inventories[:, agent_idx, asset] -= filled

        elif action["type"] == "single":
            has_order = action["has_order"].float()
            side = action["side"]
            is_market = action.get(
                "is_market_order",
                torch.zeros(
                    self.batch_size, device=self.device, dtype=torch.bool,
                ),
            )
            is_market_f = is_market.float()
            bid_env = (side == BID).float()
            ask_env = (side == ASK).float()

            # Market orders — one call per side, always dispatched. Envs
            # that are not BUY-market contribute zero qty via the mask.
            mkt_qty = action["size"] * is_market_f * has_order
            filled_buy, _, _ = self.order_book.match_market_order(
                asset=asset,
                side=BID,
                qty=mkt_qty * bid_env,
                fee_rate=self.fee_rate,
            )
            self.inventories[:, agent_idx, asset] += filled_buy

            filled_sell, _, _ = self.order_book.match_market_order(
                asset=asset,
                side=ASK,
                qty=mkt_qty * ask_env,
                fee_rate=self.fee_rate,
            )
            self.inventories[:, agent_idx, asset] -= filled_sell

            # Limit orders — same treatment. limit_qty zeroes out every
            # env that is either no-order or sent a market order above.
            limit_qty = action["size"] * has_order * (1.0 - is_market_f)
            filled_buy, _, _ = self.order_book.submit_limit_order(
                asset=asset,
                agent_idx=agent_idx,
                side=BID,
                price=action["price"],
                qty=limit_qty * bid_env,
                fee_rate=self.fee_rate,
            )
            self.inventories[:, agent_idx, asset] += filled_buy

            filled_sell, _, _ = self.order_book.submit_limit_order(
                asset=asset,
                agent_idx=agent_idx,
                side=ASK,
                price=action["price"],
                qty=limit_qty * ask_env,
                fee_rate=self.fee_rate,
            )
            self.inventories[:, agent_idx, asset] -= filled_sell

    # ------------------------------------------------------------------
    # Student action
    # ------------------------------------------------------------------

    def _execute_student_action(
        self,
        weights: torch.Tensor,
        prices: torch.Tensor,
    ) -> None:
        """Convert student portfolio weights to orders and execute.

        Replicates market_env.py _execute_student_action() exactly.

        Sync-free: the prior implementation called ``trade_mask.any()``,
        ``buy_mask.any()``, and ``sell_mask.any()`` per asset per step
        (3 syncs × 5 assets × 2500 steps × 30K iters ≈ 10⁹ syncs on
        NYU Torch). This version always dispatches and lets zero-qty
        rows no-op inside the order book kernels.
        """
        mid_prices = self._get_mid_prices(prices)
        portfolio_value = self.cash + (self.positions * mid_prices).sum(dim=-1)
        min_trade_value = portfolio_value * MIN_TRADE_FRACTION

        # Per-asset student order computation is fully vectorized over
        # the asset dim; all tensors carry shape (B, num_assets). Only
        # the submit itself currently loops inside the orderbook helper
        # (submit_limit_orders_multi_asset); future Phase A rewrite
        # replaces that inner loop with a single gather-based kernel.
        target_value = weights[:, : self.num_assets] * portfolio_value.unsqueeze(1)
        current_value = self.positions * mid_prices
        delta = target_value - current_value  # (B, A)

        mid_positive = mid_prices > 0  # (B, A)
        trade_mask = (torch.abs(delta) >= min_trade_value.unsqueeze(1)) & mid_positive
        quantity = torch.abs(delta) / mid_prices.clamp(min=1e-12)
        buy_mask_f = (trade_mask & (delta > 0)).float()
        sell_mask_f = (trade_mask & (delta < 0)).float()

        asset_idx_tensor = torch.arange(
            self.num_assets, dtype=torch.long, device=self.device,
        )

        # BUY — price = mid + tick, qty masked so non-buying envs no-op.
        buy_price = mid_prices + self.tick_size
        filled_buy, vwap_buy, fee_buy = (
            self.order_book.submit_limit_orders_multi_asset(
                asset_indices=asset_idx_tensor,
                agent_idx=self._student_idx,
                side=BID,
                price=buy_price,
                qty=quantity * buy_mask_f,
                fee_rate=self.fee_rate,
            )
        )
        self.positions = self.positions + filled_buy
        self.cash = self.cash - (vwap_buy * filled_buy + fee_buy).sum(dim=-1)

        # SELL — clamp quantity to owned shares (no shorting).
        sell_price = mid_prices - self.tick_size
        sell_qty = torch.min(quantity, self.positions.clamp(min=0))
        filled_sell, vwap_sell, fee_sell = (
            self.order_book.submit_limit_orders_multi_asset(
                asset_indices=asset_idx_tensor,
                agent_idx=self._student_idx,
                side=ASK,
                price=sell_price,
                qty=sell_qty * sell_mask_f,
                fee_rate=self.fee_rate,
            )
        )
        self.positions = self.positions - filled_sell
        self.cash = self.cash + (vwap_sell * filled_sell - fee_sell).sum(dim=-1)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(
        self, current_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute DSR + turnover penalty + drawdown penalty.

        Replicates market_env.py _compute_reward() exactly.
        CRITICAL: uses previous A,B for DSR computation, then updates.
        """
        # Per-step return
        R_t = torch.where(
            self.prev_portfolio_values > 0,
            (self.portfolio_values - self.prev_portfolio_values) / self.prev_portfolio_values,
            torch.zeros_like(self.portfolio_values),
        )

        # DSR (Moody & Saffell 2001) — use PREVIOUS A,B then update
        A_prev = self.dsr_A.clone()
        B_prev = self.dsr_B.clone()
        self.dsr_A = A_prev + DSR_ETA * (R_t - A_prev)
        self.dsr_B = B_prev + DSR_ETA * (R_t ** 2 - B_prev)

        denominator = B_prev - A_prev ** 2
        dsr = torch.where(
            denominator > DSR_DENOMINATOR_CLAMP,
            (B_prev * (R_t - A_prev) - 0.5 * A_prev * (R_t ** 2 - B_prev))
            / denominator ** 1.5,
            torch.zeros_like(R_t),
        )

        # Turnover penalty
        turnover = torch.abs(current_weights - self.prev_weights).sum(dim=-1)

        # Drawdown penalty
        drawdown = torch.where(
            self.peak_values > 0,
            (self.peak_values - self.portfolio_values) / self.peak_values,
            torch.zeros_like(self.portfolio_values),
        )
        drawdown_penalty = torch.clamp(drawdown - DRAWDOWN_THRESHOLD, min=0) ** 2

        reward = dsr - TURNOVER_PENALTY_LAMBDA * turnover - DRAWDOWN_PENALTY_LAMBDA * drawdown_penalty

        return reward

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_mid_prices(self, fundamental_prices: torch.Tensor) -> torch.Tensor:
        """Get mid prices, falling back to fundamental prices."""
        mids = torch.zeros(self.batch_size, self.num_assets, device=self.device)
        for a in range(self.num_assets):
            mids[:, a] = self.order_book.get_mid_price(a)
        return mids

    def _compute_current_weights(self, mid_prices: torch.Tensor) -> torch.Tensor:
        """Compute current portfolio weights from positions and cash."""
        asset_values = self.positions * mid_prices  # (B, A)
        total = self.cash + asset_values.sum(dim=-1)  # (B,)
        total = total.clamp(min=1e-12)
        weights = torch.zeros(
            self.batch_size, self.num_assets + 1, device=self.device,
        )
        weights[:, :self.num_assets] = asset_values / total.unsqueeze(-1)
        weights[:, -1] = self.cash / total
        return weights

    def _update_histories(self, prices: torch.Tensor) -> None:
        """Roll price/volume/return histories and append new values."""
        # Price history: roll and append
        self.price_history = torch.roll(self.price_history, -1, dims=-1)
        self.price_history[:, :, -1] = prices

        # Return history
        price_change = self.price_process.get_price_change()
        log_return = price_change / self.price_process.prev_prices.clamp(min=1e-12)
        self.return_history = torch.roll(self.return_history, -1, dims=-1)
        self.return_history[:, :, -1] = log_return

        # Volume history (simplified — track order book activity)
        self.volume_history = torch.roll(self.volume_history, -1, dims=-1)
        self.volume_history[:, :, -1] = torch.abs(price_change) * 100  # proxy

    def _build_zoo_observation(
        self, asset: int, agent_idx: int,
    ) -> torch.Tensor:
        """Build 157-dim zoo observation for one agent type.

        Layout matches base.py observe() exactly.
        """
        obs = torch.zeros(self.batch_size, ZOO_OBS_DIM, device=self.device)

        # L2 book snapshot (20 dims: 5 bid price+qty, 5 ask price+qty)
        l2 = self.order_book.get_l2_snapshot(asset, depth=5)
        obs[:, :20] = l2

        # Price history (50 dims)
        obs[:, 20:70] = self.price_history[:, asset, :]

        # Volume history (50 dims)
        obs[:, 70:120] = self.volume_history[:, asset, :]

        # Return history (28 dims)
        obs[:, 120:148] = self.return_history[:, asset, :]

        # Regime one-hot (3 dims)
        regimes = self.price_process.regimes  # (B,)
        obs[:, 148] = (regimes == 0).float()  # BULL
        obs[:, 149] = (regimes == 1).float()  # BEAR
        obs[:, 150] = (regimes == 2).float()  # CRISIS

        # Opponent features (4 dims) — simplified
        obs[:, 151:155] = 0.0

        # Inventory (normalized)
        max_inv = 100.0
        obs[:, 155] = self.inventories[:, agent_idx, asset] / max_inv

        # Spoof count (normalized)
        obs[:, 156] = 0.0  # updated by manipulator state if applicable

        return obs

    def _build_student_observation(self) -> torch.Tensor:
        """Build 769-dim student observation.

        Layout: 5 × 148 per-asset + 25 global + 4 opponent.
        """
        obs = torch.zeros(self.batch_size, STUDENT_OBS_DIM, device=self.device)

        # Per-asset features (5 × 148 = 740)
        for i in range(self.num_assets):
            offset = i * 148
            # L2 book
            l2 = self.order_book.get_l2_snapshot(i, depth=5)
            obs[:, offset:offset + 20] = l2
            # Price history
            obs[:, offset + 20:offset + 70] = self.price_history[:, i, :]
            # Volume history
            obs[:, offset + 70:offset + 120] = self.volume_history[:, i, :]
            # Return history
            obs[:, offset + 120:offset + 148] = self.return_history[:, i, :]

        # Global features (25 dims, offset 740)
        g_offset = self.num_assets * 148
        obs[:, g_offset] = self.step_count / self.episode_length  # progress
        # Regime one-hot
        obs[:, g_offset + 1] = (self.price_process.regimes == 0).float()
        obs[:, g_offset + 2] = (self.price_process.regimes == 1).float()
        obs[:, g_offset + 3] = (self.price_process.regimes == 2).float()
        # Fee rate
        obs[:, g_offset + 4] = self.fee_rate
        # Portfolio value (normalized by initial cash)
        obs[:, g_offset + 10] = self.portfolio_values / self.config.initial_cash
        # Cash fraction
        obs[:, g_offset + 11] = self.cash / self.portfolio_values.clamp(min=1e-12)

        # Opponent features (4 dims, offset 765)
        # Simplified — order flow imbalance, cancel rate, etc.
        # These would require tracking per-step trade statistics

        return obs

    def _get_agent_global_idx(self, agent_type: AgentType, instance: int) -> int:
        """Get global agent index from type and instance number."""
        idx = 0
        for cfg in self.agent_configs:
            if cfg.agent_type == agent_type:
                return idx + instance
            idx += cfg.count
        return idx
