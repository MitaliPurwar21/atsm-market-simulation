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
        # Cached manipulator action slices, populated once per env-step.
        # Keyed by instance_idx in [0, _manip_count).
        self._manip_action_cache: dict[int, dict[str, torch.Tensor]] = {}

        # Precompute EMA weights for momentum agents
        self._fast_ema_weights: torch.Tensor | None = None
        self._slow_ema_weights: torch.Tensor | None = None

        # Agent parameters (extracted from configs)
        self._setup_agent_params()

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
        self._manip_action_cache = {}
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
        """Extract agent parameters from configs and precompute constants."""
        agent_idx = 0
        for cfg in self.agent_configs:
            if cfg.agent_type == AgentType.MANIPULATOR:
                params = cfg.params if cfg.params is not None else type(cfg.params)()
                for _ in range(cfg.count):
                    self._manip_agent_indices.append(agent_idx)
                    agent_idx += 1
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
        self._manip_action_cache.clear()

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
        # many instances the caller iterates. Populate caches upfront.
        self._precompute_manipulator_actions()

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
        env-step and populate the per-instance action cache.

        The state has N = batch_size * count. We build a concatenated mid
        tensor of shape (N,) by stacking per-asset mid views, call step()
        exactly once, then slice the (N,)-shaped outputs into count
        per-instance (batch_size,)-shaped views keyed by instance_idx.

        Instances use round-robin assets: instance i → asset (i % num_assets).
        """
        self._manip_action_cache.clear()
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
            self._manip_action_cache[i] = {
                "type": "single",
                "side": side[start:end],
                "price": price[start:end],
                "size": size[start:end],
                "has_order": has_order[start:end],
                "cancel_spoofs": cancel_spoofs[start:end],
                "is_market_order": is_market[start:end],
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
        if agent_type == AgentType.MARKET_MAKER:
            params = cfg.params
            bid, ask, bid_qty, ask_qty, bid_mask, ask_mask = compute_mm_rule_based(
                mid, price_history, inventory,
                step=self.step_count,
                episode_length=self.episode_length,
                base_gamma=getattr(params, 'base_gamma', 0.1),
                aggressiveness=cfg.aggressiveness,
                kappa=getattr(params, 'kappa', 1.5),
                max_inventory=getattr(params, 'max_inventory', 100.0),
                tick_size=self.tick_size,
            )
            return {
                "type": "mm_dual",
                "bid_price": bid, "ask_price": ask,
                "bid_size": bid_qty, "ask_size": ask_qty,
                "has_order": bid_mask | ask_mask,
                "bid_mask": bid_mask, "ask_mask": ask_mask,
                "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
            }

        elif agent_type == AgentType.MOMENTUM:
            params = cfg.params
            side, price, size, has_order = compute_momentum_rule_based(
                mid, price_history, inventory,
                fast_weights=self._fast_ema_weights,
                slow_weights=self._slow_ema_weights,
                base_threshold=getattr(params, 'base_threshold', 0.01),
                aggressiveness=cfg.aggressiveness,
                max_position=getattr(params, 'max_position', 200.0),
                tick_size=self.tick_size,
            )
            return {
                "type": "single", "side": side, "price": price,
                "size": size, "has_order": has_order,
                "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
            }

        elif agent_type == AgentType.MEAN_REVERSION:
            params = cfg.params
            side, price, size, has_order = compute_mr_rule_based(
                mid, price_history, inventory,
                base_z_threshold=getattr(params, 'base_z_threshold', 1.5),
                aggressiveness=cfg.aggressiveness,
                max_position=getattr(params, 'max_position', 200.0),
                tick_size=self.tick_size,
            )
            return {
                "type": "single", "side": side, "price": price,
                "size": size, "has_order": has_order,
                "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
            }

        elif agent_type == AgentType.NOISE:
            side, price, size, has_order, cancel_flag = compute_noise_actions(
                mid, aggressiveness=cfg.aggressiveness,
                tick_size=self.tick_size, gen=self._gen, device=self.device,
            )
            return {
                "type": "single", "side": side, "price": price,
                "size": size, "has_order": has_order,
                "cancel_flag": cancel_flag,
                "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
            }

        elif agent_type == AgentType.INSTITUTIONAL:
            # Per-instance index into _inst_remaining_target / _inst_vol_history
            # (shape (batch_size, n_inst[, 20])). Earlier code hardcoded
            # inst_idx=0 — at cfg.count>1 every institutional instance read
            # slot 0 and behaved identically (silent duplication, no crash).
            inst_idx = instance_idx
            if self._inst_remaining_target is not None:
                remaining = self._inst_remaining_target[:, inst_idx]
            else:
                remaining = torch.zeros(self.batch_size, device=self.device)
            vol_hist = self._inst_vol_history if self._inst_vol_history is not None else torch.zeros(
                self.batch_size, 1, 20, device=self.device,
            )
            params = cfg.params
            side, price, size, has_order = compute_institutional_actions(
                mid, remaining, step=self.step_count,
                episode_length=self.episode_length,
                vol_history=vol_hist[:, inst_idx:inst_idx+1, :].squeeze(1) if vol_hist.dim() == 3 else vol_hist,
                volatility_adaptive=getattr(params, 'volatility_adaptive', True),
                volatility_threshold=getattr(params, 'volatility_threshold', 2.0),
                tick_size=self.tick_size,
            )
            return {
                "type": "single", "side": side, "price": price,
                "size": size, "has_order": has_order,
                "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
            }

        elif agent_type == AgentType.MANIPULATOR:
            # Read pre-sliced action from cache populated by
            # _precompute_manipulator_actions at start of env-step.
            cached = self._manip_action_cache.get(instance_idx)
            if cached is not None:
                return cached

        # Fallback: no order
        return {
            "type": "single",
            "side": torch.zeros(self.batch_size, device=self.device, dtype=torch.long),
            "price": torch.zeros(self.batch_size, device=self.device),
            "size": torch.zeros(self.batch_size, device=self.device),
            "has_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
            "is_market_order": torch.zeros(self.batch_size, device=self.device, dtype=torch.bool),
        }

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

        for i in range(self.num_assets):
            target_value = weights[:, i] * portfolio_value
            current_value = self.positions[:, i] * mid_prices[:, i]
            delta = target_value - current_value

            # Masks stay on-GPU; no .any() branch guards here.
            mid_positive = mid_prices[:, i] > 0
            trade_mask = (torch.abs(delta) >= min_trade_value) & mid_positive
            trade_mask_f = trade_mask.float()

            quantity = torch.abs(delta) / mid_prices[:, i].clamp(min=1e-12)
            buy_mask_f = (trade_mask & (delta > 0)).float()
            sell_mask_f = (trade_mask & (delta < 0)).float()

            # BUY — always dispatched. Non-buying envs contribute 0 qty.
            buy_price = mid_prices[:, i] + self.tick_size
            filled_buy, vwap_buy, fee_buy = self.order_book.submit_limit_order(
                asset=i,
                agent_idx=self._student_idx,
                side=BID,
                price=buy_price,
                qty=quantity * buy_mask_f,
                fee_rate=self.fee_rate,
            )
            self.positions[:, i] += filled_buy
            self.cash -= vwap_buy * filled_buy + fee_buy

            # SELL — always dispatched. Clamp to owned shares (no shorting).
            sell_price = mid_prices[:, i] - self.tick_size
            sell_qty = torch.min(quantity, self.positions[:, i].clamp(min=0))
            filled_sell, vwap_sell, fee_sell = self.order_book.submit_limit_order(
                asset=i,
                agent_idx=self._student_idx,
                side=ASK,
                price=sell_price,
                qty=sell_qty * sell_mask_f,
                fee_rate=self.fee_rate,
            )
            self.positions[:, i] -= filled_sell
            self.cash += vwap_sell * filled_sell - fee_sell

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
