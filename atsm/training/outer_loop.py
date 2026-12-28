"""Outer loop: Teacher-student co-training with adaptive warmup.

Orchestrates the full training cycle:
    Phase 1 (Burn-in): Fixed easy config until student Sharpe > 0.2
    Phase 2 (Blend): Teacher active, blended with easy config
    Phase 3 (Full): Teacher fully controls market configuration

Each outer iteration:
    1. Compute teacher observation from student history
    2. Teacher selects market config (or use warmup/blend)
    3. Run student for one full episode
    4. Compute teacher ZPD reward
    5. Update both teacher and student via PPO

Source: PLAN Part 8, lines 716-729; Part 6, lines 635-641
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any, Callable

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.agents.student.reward import RewardCalculator
from atsm.agents.teacher.bo_teacher import BOTeacher
from atsm.agents.teacher.config_validator import (
    get_easy_config,
    validate_teacher_config,
)
from atsm.agents.teacher.curriculum_embedder import CurriculumEmbedder
from atsm.agents.teacher.ppo_teacher import PPOTeacherNetwork
from atsm.agents.teacher.reward import TeacherRewardCalculator
from atsm.core.constants import (
    BLEND_INCREMENT,
    BLEND_INITIAL_RATIO,
    WARMUP_SHARPE_THRESHOLD,
)
from atsm.core.types import (
    AgentConfig,
    AgentType,
    MarketConfig,
    PPOConfig,
    Shock,
    StudentConfig,
    TeacherConfig,
    TeacherObservation,
)
from atsm.envs.market_env import MultiAssetMarketEnv
from atsm.envs.vectorized_market import VectorizedMarketEnv
from atsm.training.direct import (
    HALF_SPREAD,
    RecentEpisodes,
    ReferenceMarket,
    direct_update,
    record_episode,
    with_random_start,
)
from atsm.training.ppo import PPOAgent, RolloutBuffer

logger = logging.getLogger(__name__)

# Max number of distinct VectorizedMarketEnv instances held in the per-
# outer-loop LRU cache. Each entry costs roughly
#     batch_size * num_agents * num_assets * 2 * 400 * 4 bytes
# for the order book plus per-agent inventories and shared histories,
# i.e. ~300 MB (num_agents=16) to ~1 GB (num_agents=49) at batch_size=
# 1024. The teacher's discrete action space (see
# ``TEACHER_DISCRETE_DIMS`` and enforcement in ``config_validator``)
# produces a fairly wide range of ``num_agents`` values; profiling on a
# short run showed ~10 unique values after ~200 iterations.
#
# Cap=12: sized to cover observed teacher curriculum (~8-10 distinct
# ``num_agents`` values over 30 min of training per job 6421336 logs),
# preventing the thrash-evict-rebuild loop that grew per-iter wall time
# from 1.1 min to 4.7 min between iters 20 and 40.
#
# Prior history:
#   cap=16 → OOM-like allocator fragmentation stalls at ~2.5 hr (job 5973800)
#   cap=5  → constant miss rate, per-iter time degradation (job 6421336)
#   cap=12 → middle ground; expandable_segments (set via
#            PYTORCH_CUDA_ALLOC_CONF in sbatch) limits fragmentation impact
#
# Memory cost: each cached env ~1.5-2 GB → 12 entries ≈ 18-24 GB on
# batch_size=512. L40S has 44 GB allocatable, leaves ~20 GB headroom for
# student network, transformer activations, price process, and PPO
# rollout buffers. If VRAM becomes tight, drop to 10.
_GPU_ENV_CACHE_CAPACITY: int = 12


def _get_or_build_gpu_env(
    cache: "OrderedDict[int, VectorizedMarketEnv]",
    batch_size: int,
    market_config: MarketConfig,
    agent_configs: list[Any],
    trained_zoo_networks: dict | None,
    device: torch.device,
    seed: int,
) -> VectorizedMarketEnv:
    """Return a VectorizedMarketEnv for ``market_config`` via LRU cache.

    The key is ``num_agents = sum(count) + 1`` (student). An env with a
    matching ``num_agents`` is reconfigured in-place; otherwise a new env
    is constructed and inserted, evicting the least-recently-used entry
    when the cache exceeds :data:`_GPU_ENV_CACHE_CAPACITY`.

    Rebuilding VectorizedMarketEnv every outer iteration was a major
    source of GPU idle time (job 6165887 and predecessors were killed by
    NYU's <50%% utilization policy). The cache eliminates that rebuild
    cost after the first few distinct ``num_agents`` values are seen.

    Args:
        cache: Mutable LRU cache owned by the outer loop.
        batch_size: Parallel environments per iteration (fixed at init).
        market_config: Teacher-selected MarketConfig for this iteration.
        agent_configs: Teacher-selected AgentConfig list.
        trained_zoo_networks: Optional dict of RL zoo networks per type.
        device: Torch device (CUDA expected).
        seed: Per-iteration random seed.

    Returns:
        VectorizedMarketEnv ready for :meth:`reset` / :meth:`step`.
    """
    num_agents = sum(cfg.count for cfg in agent_configs) + 1
    env = cache.get(num_agents)
    if env is None:
        env = VectorizedMarketEnv(
            batch_size=batch_size,
            market_config=market_config,
            agent_configs=agent_configs,
            trained_zoo_networks=trained_zoo_networks,
            device=device,
            seed=seed,
        )
        cache[num_agents] = env
        if len(cache) > _GPU_ENV_CACHE_CAPACITY:
            evicted_key, _ = cache.popitem(last=False)
            # Intentionally do NOT call ``torch.cuda.empty_cache()`` here.
            # PyTorch's caching allocator reclaims the freed blocks and
            # hands them to the next ``VectorizedMarketEnv`` construction
            # with no cudaMalloc cost; calling empty_cache would defeat
            # the allocator and reintroduce the allocation latency we
            # are trying to avoid.
            logger.info(
                "gpu_env_cache evicted num_agents=%d (cache_size=%d)",
                evicted_key,
                len(cache),
            )
        logger.info(
            "gpu_env_cache miss num_agents=%d (cache_size=%d)",
            num_agents,
            len(cache),
        )
    else:
        # Move to MRU and reconfigure in-place with the latest dict of
        # trained zoo networks (curriculum may have activated new types).
        cache.move_to_end(num_agents)
        env.reconfigure(
            market_config=market_config,
            agent_configs=agent_configs,
            seed=seed,
            trained_zoo_networks=trained_zoo_networks,
        )
    return env


def train_outer_loop(
    student_network: Any,
    teacher_network: PPOTeacherNetwork | None = None,
    bo_teacher: BOTeacher | None = None,
    base_config: MarketConfig | None = None,
    base_agents: list[AgentConfig] | None = None,
    student_ppo_config: PPOConfig | None = None,
    teacher_ppo_config: PPOConfig | None = None,
    outer_iterations: int = 5000,
    device: torch.device | None = None,
    seed: int = 42,
    student_config: StudentConfig | None = None,
    teacher_config: TeacherConfig | None = None,
    trained_zoo_networks: dict | None = None,
    use_gpu_env: bool = False,
    gpu_batch_size: int = 2048,
    log_callback: Callable[[dict], None] | None = None,
    start_iteration: int = 0,
    initial_state: dict[str, Any] | None = None,
    wall_limit_sec: float | None = None,
    wall_start: float | None = None,
    save_every_n_iters: int | None = None,
    save_callback: Callable[[int, dict[str, Any]], None] | None = None,
    use_fixed_config: bool = False,
) -> dict[str, Any]:
    """Run the teacher-student co-training outer loop.

    Args:
        student_network: Student network (AssetTemporalTransformer).
        teacher_network: PPO teacher network. If None, uses random config.
        bo_teacher: Bayesian Optimization teacher. If provided, uses BO
            suggest/observe API instead of PPO for teacher updates.
        student_config: Student config for reward shaping params. If None,
            falls back to constants.py defaults.
        teacher_config: Teacher config for ZPD and warmup params. If None,
            falls back to constants.py defaults.
        trained_zoo_networks: Optional dict mapping AgentType to trained
            ZooRLNetwork. Passed to MultiAssetMarketEnv for RL zoo agents.
        base_config: Base market config for defaults.
        base_agents: Agent population of the base market. Defaults to the
            small population of get_easy_config.
        student_ppo_config: PPO config for student updates.
        teacher_ppo_config: PPO config for teacher updates.
        outer_iterations: Number of outer loop iterations.
        device: Torch device.
        seed: Random seed.

    Returns:
        Dict of training history.

    Source: PLAN Part 8, lines 716-729
    """
    if base_config is None:
        base_config = MarketConfig()
    if student_ppo_config is None:
        student_ppo_config = PPOConfig()
    if teacher_ppo_config is None:
        teacher_ppo_config = PPOConfig(
            lr=teacher_config.lr if teacher_config is not None else 3e-4,
            clip_eps=0.2,
            entropy_coeff=teacher_config.entropy_coeff if teacher_config is not None else 0.05,
            update_epochs=10,
            rollout_length=64,
        )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize agents
    student_agent = PPOAgent(student_network, student_ppo_config, device)
    teacher_agent = (
        PPOAgent(teacher_network, teacher_ppo_config, device)
        if teacher_network is not None
        else None
    )

    # Restore Adam optimizer moments owned by the PPOAgents. The existing
    # resume code path in scripts/train.py loaded state into a throwaway
    # Adam — the real optimizer lives inside PPOAgent and must be restored
    # here or momentum/variance estimates silently reset across the chain.
    if initial_state is not None:
        _s_opt = initial_state.get("student_optimizer_state_dict")
        if _s_opt is not None:
            student_agent.optimizer.load_state_dict(_s_opt)
        _t_opt = initial_state.get("teacher_optimizer_state_dict")
        if _t_opt is not None and teacher_agent is not None:
            teacher_agent.optimizer.load_state_dict(_t_opt)

    # Reward calculators — use config values if provided, else constants.py defaults
    teacher_reward_kwargs: dict[str, Any] = {}
    if teacher_config is not None:
        teacher_reward_kwargs.update(
            improvement_weight=teacher_config.improvement_weight,
            difficulty_weight=teacher_config.difficulty_weight,
            diversity_weight=teacher_config.diversity_weight,
            zpd_target_base=teacher_config.zpd_target_base,
            zpd_target_slope=teacher_config.zpd_target_slope,
            zpd_sigma=teacher_config.zpd_sigma,
            burn_in_iterations=teacher_config.burn_in_iterations,
            entropy_coeff=teacher_config.entropy_coeff,
            collapse_entropy_threshold=teacher_config.collapse_entropy_threshold,
            collapse_patience=teacher_config.collapse_patience,
        )
    teacher_reward_calc = TeacherRewardCalculator(**teacher_reward_kwargs)
    # Fixed random projection of recent configs into the teacher observation.
    # It receives no gradient, so its weights must be checkpointed: a fresh
    # projection after resume would change what the teacher observes.
    curriculum_embedder = CurriculumEmbedder(input_dim=27, output_dim=64).to(device)

    # Teacher rollout buffer (collects teacher experiences for PPO update)
    teacher_buffer: RolloutBuffer | None = None
    if teacher_network is not None:
        teacher_buffer = RolloutBuffer(
            buffer_size=teacher_ppo_config.rollout_length,
            obs_dim=200,
            action_dim=27,
        )

    # Training state
    warmup_complete = False
    blend_ratio = BLEND_INITIAL_RATIO
    student_sharpe_history: list[float] = []
    student_sortino_history: list[float] = []
    student_drawdown_history: list[float] = []
    student_winrate_history: list[float] = []
    student_return_history: list[float] = []
    student_volatility_history: list[float] = []
    config_vector_history: list[NDArray[np.float64]] = []

    # Per-regime tracking (3 regimes x running stats)
    regime_sharpes: dict[int, list[float]] = {0: [], 1: [], 2: []}

    # Per-agent-type difficulty tracking (6 agent types)
    # Tracks student Sharpe in episodes dominated by each agent type
    agent_type_sharpes: dict[int, list[float]] = {i: [] for i in range(6)}

    # History
    history: dict[str, list[float]] = {
        "student_sharpe": [],
        "reference_sharpe": [],
        "student_return": [],
        "student_sortino": [],
        "student_drawdown": [],
        "teacher_reward": [],
        "blend_ratio": [],
        "warmup_complete": [],
    }

    # All conditions warm up in the same base market. Without a teacher,
    # training simply stays there.
    if base_agents is not None:
        easy_config, easy_agents = base_config, base_agents
    else:
        easy_config, easy_agents = get_easy_config()

    # The student's progress is measured on fixed episodes of the base market.
    reference_market: ReferenceMarket | None = None
    reference_score = 0.0
    if base_agents is not None:
        reference_market = ReferenceMarket(base_config, base_agents)
        reference_score = reference_market.score(student_network)
        logger.info(
            "Reference market: equal weight has a Sharpe ratio of %.3f",
            reference_market.equal_weight,
        )

    recent_episodes = RecentEpisodes()

    # LRU cache for GPU envs keyed on num_agents. Empty until first iter.
    # Only used when use_gpu_env is True; CPU path allocates per-iter as before.
    gpu_env_cache: "OrderedDict[int, VectorizedMarketEnv]" = OrderedDict()

    # Restore bit-exact training state from checkpoint when chaining. All
    # mutable loop state (history deques, warmup flag, blend ratio, regime
    # trackers, teacher reward normalizer, teacher rollout buffer, mutated
    # teacher entropy_coeff) must come back verbatim or the post-resume
    # trajectory diverges from the unbroken run.
    if initial_state is not None:
        warmup_complete = bool(initial_state.get("warmup_complete", warmup_complete))
        blend_ratio = float(initial_state.get("blend_ratio", blend_ratio))
        recent_episodes = initial_state.get("recent_episodes", recent_episodes)
        student_sharpe_history = list(initial_state.get("student_sharpe_history", []))
        student_sortino_history = list(initial_state.get("student_sortino_history", []))
        student_drawdown_history = list(initial_state.get("student_drawdown_history", []))
        student_winrate_history = list(initial_state.get("student_winrate_history", []))
        student_return_history = list(initial_state.get("student_return_history", []))
        student_volatility_history = list(initial_state.get("student_volatility_history", []))
        config_vector_history = list(initial_state.get("config_vector_history", []))
        _saved_regime = initial_state.get("regime_sharpes")
        if isinstance(_saved_regime, dict):
            regime_sharpes = {int(k): list(v) for k, v in _saved_regime.items()}
        _saved_agent = initial_state.get("agent_type_sharpes")
        if isinstance(_saved_agent, dict):
            agent_type_sharpes = {int(k): list(v) for k, v in _saved_agent.items()}
        _saved_history = initial_state.get("history")
        if isinstance(_saved_history, dict):
            for k in history:
                if k in _saved_history:
                    history[k] = list(_saved_history[k])
        _saved_embedder = initial_state.get("curriculum_embedder")
        if _saved_embedder is not None:
            curriculum_embedder.load_state_dict(_saved_embedder)
        _saved_calc = initial_state.get("teacher_reward_calc")
        if _saved_calc is not None:
            teacher_reward_calc = _saved_calc
        _saved_buf = initial_state.get("teacher_buffer")
        if _saved_buf is not None and teacher_buffer is not None:
            teacher_buffer = _saved_buf
        _saved_entropy = initial_state.get("teacher_entropy_coeff")
        if _saved_entropy is not None:
            teacher_ppo_config.entropy_coeff = float(_saved_entropy)

    # Caller-provided wall_start (e.g., process entry in scripts/train.py)
    # is preferred so BC pretraining and other pre-loop setup costs
    # count against the SLURM walltime budget. Fall back to local time
    # if caller didn't thread it through — matches legacy behaviour.
    if wall_start is None:
        wall_start = time.time()
    # Absolute deadline passed into the inner env-step loop so it can
    # break out mid-episode if a single iteration would run past the
    # SLURM walltime. End-of-iter check alone is insufficient: one
    # slow iteration + no intra-iter bailout = SIGKILL, no checkpoint.
    wall_deadline = (
        wall_start + wall_limit_sec if wall_limit_sec is not None else None
    )
    # Per-iteration wall budget tracker. Pre-iter check uses max observed
    # iter duration (× safety factor) to decide whether starting the next
    # iteration would finish before deadline. Covers H1: PPO update phase
    # runs AFTER mid-episode env-step break, so end-of-iter wall check
    # alone can still let SIGKILL land during PPO.
    iter_durations: list[float] = []
    _PRE_ITER_SAFETY = 1.3

    if wall_limit_sec is not None and not use_gpu_env:
        logger.warning(
            "wall_limit_sec=%s set but use_gpu_env=False — CPU env-step "
            "path has no intra-iter wall check; SIGKILL risk if single "
            "iter > budget",
            wall_limit_sec,
        )

    def _snapshot_state(it: int) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "warmup_complete": warmup_complete,
            "blend_ratio": blend_ratio,
            "student_sharpe_history": list(student_sharpe_history),
            "student_sortino_history": list(student_sortino_history),
            "student_drawdown_history": list(student_drawdown_history),
            "student_winrate_history": list(student_winrate_history),
            "student_return_history": list(student_return_history),
            "student_volatility_history": list(student_volatility_history),
            "config_vector_history": list(config_vector_history),
            "regime_sharpes": {k: list(v) for k, v in regime_sharpes.items()},
            "agent_type_sharpes": {k: list(v) for k, v in agent_type_sharpes.items()},
            "history": {k: list(v) for k, v in history.items()},
            "teacher_reward_calc": teacher_reward_calc,
            "teacher_buffer": teacher_buffer,
            "recent_episodes": recent_episodes,
            "curriculum_embedder": curriculum_embedder.state_dict(),
            "teacher_entropy_coeff": teacher_ppo_config.entropy_coeff,
            "next_iteration": it + 1,
            # PPOAgent-owned Adam state — caller threads these to
            # save_checkpoint so resume restores momentum/variance.
            "__student_optimizer_state__": student_agent.optimizer.state_dict(),
        }
        if teacher_agent is not None:
            snap["__teacher_optimizer_state__"] = teacher_agent.optimizer.state_dict()
        return snap

    early_exit = False
    last_completed = start_iteration - 1

    for iteration in range(start_iteration, outer_iterations):
        # Pre-iter wall-budget check (H1 fix). Budget = max observed iter
        # duration × safety factor. Refuse to start an iter that cannot
        # finish + save before deadline. Skip on iter 0 (no history yet).
        if wall_deadline is not None and iter_durations:
            est_iter_cost = max(iter_durations) * _PRE_ITER_SAFETY
            if time.time() + est_iter_cost >= wall_deadline:
                logger.info(
                    "Pre-iter wall check: est=%.1fs next-iter + now >= "
                    "deadline at iter %d — exiting early to save",
                    est_iter_cost, iteration,
                )
                early_exit = True
                if save_callback is not None and last_completed >= start_iteration:
                    try:
                        save_callback(last_completed + 1, _snapshot_state(last_completed))
                    except Exception as e:  # noqa: BLE001
                        logger.error("pre-iter wall-exit save_callback failed: %s", e)
                break

        _iter_start = time.time()
        training_progress = iteration / max(outer_iterations, 1)

        # --- Step 1: Build teacher observation (all 200 dims) ---
        # Per-regime performance: mean, min, max Sharpe for each regime
        per_regime_perf = np.zeros(9, dtype=np.float64)
        for r in range(3):
            rs = regime_sharpes[r]
            if rs:
                per_regime_perf[r * 3] = float(np.mean(rs[-50:]))
                per_regime_perf[r * 3 + 1] = float(np.min(rs[-50:]))
                per_regime_perf[r * 3 + 2] = float(np.max(rs[-50:]))

        # Per-agent-type difficulty: mean Sharpe vs each agent type
        per_agent_diff = np.zeros(6, dtype=np.float64)
        for at_idx in range(6):
            at_sharpes = agent_type_sharpes[at_idx]
            if at_sharpes:
                per_agent_diff[at_idx] = float(np.mean(at_sharpes[-50:]))

        teacher_obs = _build_teacher_observation(
            device=device,
            curriculum_embedder=curriculum_embedder,
            sharpe_history=student_sharpe_history,
            training_progress=training_progress,
            sortino_history=student_sortino_history,
            drawdown_history=student_drawdown_history,
            winrate_history=student_winrate_history,
            return_history=student_return_history,
            volatility_history=student_volatility_history,
            per_regime_performance=per_regime_perf,
            per_agent_difficulty=per_agent_diff,
            config_history=config_vector_history,
        )
        teacher_obs_flat = teacher_obs.flatten()

        # --- Step 2: Select market config ---
        if base_agents is not None:
            easy_config = with_random_start(base_config, seed + iteration)
        teacher_log_prob_val = 0.0
        teacher_value_val = 0.0

        if not warmup_complete:
            # Phase 1: Fixed easy config
            market_config = easy_config
            agent_configs = easy_agents
            config_vector = np.zeros(27, dtype=np.float64)
            teacher_discrete = np.zeros(8, dtype=np.int64)
            teacher_continuous = np.zeros(19, dtype=np.float64)
        elif teacher_network is not None:
            # Phase 2/3: Teacher selects config
            obs_tensor = torch.tensor(
                teacher_obs_flat, dtype=torch.float32, device=device
            ).unsqueeze(0)

            with torch.no_grad():
                teacher_action, teacher_log_prob, _, teacher_value, _ = (
                    teacher_network.get_action_and_value(obs_tensor)
                )

            teacher_log_prob_val = teacher_log_prob.item()
            teacher_value_val = teacher_value.item()

            action_np = teacher_action.cpu().numpy().squeeze(0)
            teacher_discrete = action_np[:8].astype(np.int64)
            teacher_continuous = action_np[8:]

            market_config, agent_configs, config_vector = validate_teacher_config(
                teacher_discrete, teacher_continuous, base_config
            )

            # Blend with easy config during Phase 2
            if blend_ratio < 1.0:
                market_config, agent_configs = _blend_configs(
                    market_config,
                    agent_configs,
                    easy_config,
                    easy_agents,
                    blend_ratio,
                )
                blend_ratio = min(blend_ratio + BLEND_INCREMENT, 1.0)
        elif bo_teacher is not None:
            # Phase 2/3: BO teacher suggests config via GP/EI
            teacher_discrete, teacher_continuous = bo_teacher.suggest()
            market_config, agent_configs, config_vector = validate_teacher_config(
                teacher_discrete, teacher_continuous, base_config
            )

            # Blend with easy config during Phase 2
            if blend_ratio < 1.0:
                market_config, agent_configs = _blend_configs(
                    market_config,
                    agent_configs,
                    easy_config,
                    easy_agents,
                    blend_ratio,
                )
                blend_ratio = min(blend_ratio + BLEND_INCREMENT, 1.0)
        elif use_fixed_config:
            # No teacher: always the base market
            market_config = easy_config
            agent_configs = easy_agents
            config_vector = np.zeros(27, dtype=np.float64)
            teacher_discrete = np.zeros(8, dtype=np.int64)
            teacher_continuous = np.zeros(19, dtype=np.float64)
        else:
            # Random teacher (baseline)
            rng = np.random.default_rng(seed + iteration)
            teacher_discrete = np.array(
                [rng.integers(0, K) for K in [11, 11, 11, 6, 11, 4, 3, 6]],
                dtype=np.int64,
            )
            teacher_continuous = rng.uniform(-1.0, 1.0, 19).astype(np.float64)
            market_config, agent_configs, config_vector = validate_teacher_config(
                teacher_discrete, teacher_continuous, base_config
            )

        # --- Step 3: Run student episode ---
        if use_gpu_env and device is not None and device.type == "cuda":
            gpu_env = _get_or_build_gpu_env(
                cache=gpu_env_cache,
                batch_size=gpu_batch_size,
                market_config=market_config,
                agent_configs=agent_configs,
                trained_zoo_networks=trained_zoo_networks,
                device=device,
                seed=seed + iteration,
            )
            episode_metrics = _run_student_episode_gpu(
                env=gpu_env,
                network=student_network,
                ppo_agent=student_agent,
                ppo_config=student_ppo_config,
                device=device,
                student_config=student_config,
                wall_deadline=wall_deadline,
            )
        else:
            env = MultiAssetMarketEnv(
                config=market_config,
                agent_configs=agent_configs,
                seed=seed + iteration,
                trained_zoo_networks=trained_zoo_networks,
            )
            episode_metrics = _run_student_episode(
                env=env,
                network=student_network,
                ppo_agent=student_agent,
                ppo_config=student_ppo_config,
                device=device,
                student_config=student_config,
                recent_episodes=recent_episodes,
            )
        reference_improvement = None
        if reference_market is not None:
            new_score = reference_market.score(student_network)
            reference_improvement = new_score - reference_score
            reference_score = new_score
        episode_return = episode_metrics["return"]
        episode_sharpe = episode_metrics["sharpe"]

        # Track all metrics for full teacher observation
        student_sharpe_history.append(episode_sharpe)
        student_sortino_history.append(episode_metrics["sortino"])
        student_drawdown_history.append(episode_metrics["max_drawdown"])
        student_winrate_history.append(episode_metrics.get("win_rate", float(episode_metrics["return"] > 0)))
        student_return_history.append(episode_metrics["return"])
        student_volatility_history.append(episode_metrics["volatility"])
        config_vector_history.append(config_vector)

        # Track per-regime performance
        # Use actual env regime (from market config), not teacher_discrete
        # which is all-zeros during warmup
        regime_idx_val = int(market_config.regime.initial)

        # Track per-agent-type difficulty: which agent type dominates this config?
        # Use the agent type with highest count as the "dominant" type
        if agent_configs:
            dominant_type = max(agent_configs, key=lambda ac: ac.count)
            type_idx = list(AgentType).index(dominant_type.agent_type)
            if 0 <= type_idx < 6:
                agent_type_sharpes[type_idx].append(episode_sharpe)
        if 0 <= regime_idx_val <= 2:
            regime_sharpes[regime_idx_val].append(episode_sharpe)

        # --- Step 4: Compute teacher reward ---
        curriculum_entropy = None
        if teacher_network is not None:
            obs_tensor = torch.tensor(
                teacher_obs_flat, dtype=torch.float32, device=device
            ).unsqueeze(0)
            curriculum_entropy = teacher_network.get_discrete_entropy(obs_tensor)

        teacher_reward, teacher_info = teacher_reward_calc.compute(
            student_episode_sharpe=episode_sharpe,
            config_vector=config_vector,
            training_progress=training_progress,
            curriculum_entropy=curriculum_entropy,
            reference_improvement=reference_improvement,
        )

        # Propagate entropy collapse detection to PPO config
        if teacher_ppo_config.entropy_coeff != teacher_reward_calc.entropy_coeff:
            logger.info(
                "Updating teacher entropy_coeff: %.4f -> %.4f",
                teacher_ppo_config.entropy_coeff,
                teacher_reward_calc.entropy_coeff,
            )
            teacher_ppo_config.entropy_coeff = teacher_reward_calc.entropy_coeff

        # --- Step 4b: Store teacher experience and update ---
        if teacher_buffer is not None and teacher_agent is not None and warmup_complete:
            teacher_buffer.add(
                obs=teacher_obs_flat,
                action=np.concatenate(
                    [
                        teacher_discrete.astype(np.float64),
                        teacher_continuous,
                    ]
                ),
                log_prob=teacher_log_prob_val,
                reward=teacher_reward,
                terminated=False,
                value=teacher_value_val,
            )

            # PPO update when buffer is full (gated by burn-in)
            if teacher_buffer.ptr >= teacher_ppo_config.rollout_length:
                if teacher_reward_calc.burn_in_complete:
                    # Bootstrap from critic
                    with torch.no_grad():
                        t_obs = torch.tensor(
                            teacher_obs_flat, dtype=torch.float32, device=device
                        ).unsqueeze(0)
                        t_last_value = teacher_network.get_value(t_obs).item()  # type: ignore[union-attr]
                    teacher_buffer.compute_gae(
                        last_value=t_last_value,
                        last_terminated=False,
                        gamma=teacher_ppo_config.gamma,
                        gae_lambda=teacher_ppo_config.gae_lambda,
                    )
                    teacher_agent.update(teacher_buffer)
                teacher_buffer.reset()

        # --- Step 4c: Feed observation to BO teacher ---
        if bo_teacher is not None and warmup_complete:
            bo_teacher.observe(config_vector, teacher_reward)

        # --- Step 5: Check warmup transition ---
        _warmup_threshold = (
            teacher_config.warmup_sharpe_threshold if teacher_config is not None
            else WARMUP_SHARPE_THRESHOLD
        )
        if not warmup_complete and len(student_sharpe_history) >= 20:
            rolling_sharpe = float(np.mean(student_sharpe_history[-20:]))
            _warmup_max = (
                teacher_config.warmup_max_iters if teacher_config is not None
                else 500
            )
            # The training Sharpe ratio of an untrained student is already
            # positive in the base market, so it cannot end the warmup.
            skill = rolling_sharpe
            if reference_market is not None:
                skill = reference_score - reference_market.equal_weight
            if skill > _warmup_threshold or iteration >= _warmup_max:
                warmup_complete = True
                logger.info(
                    "Warmup complete at iteration %d (Sharpe %.3f, threshold %.3f)",
                    iteration,
                    skill,
                    _warmup_threshold,
                )

        # --- Log ---
        history["student_sharpe"].append(episode_sharpe)
        history["reference_sharpe"].append(reference_score)
        history["student_return"].append(episode_return)
        history["student_sortino"].append(episode_metrics["sortino"])
        history["student_drawdown"].append(episode_metrics["max_drawdown"])
        history["teacher_reward"].append(teacher_reward)
        history["blend_ratio"].append(blend_ratio)
        history["warmup_complete"].append(float(warmup_complete))

        # Emit per-iter metrics to external logger (e.g. W&B) if wired.
        # Guard: callback failures must not kill the outer loop. Defence-
        # in-depth alongside the caller-side guard in scripts/train.py.
        if log_callback is not None:
            try:
                log_callback({
                    "iteration": iteration + 1,
                    "student_sharpe": episode_sharpe,
                    "reference_sharpe": reference_score,
                    "student_return": episode_return,
                    "student_sortino": episode_metrics["sortino"],
                    "student_drawdown": episode_metrics["max_drawdown"],
                    "teacher_reward": teacher_reward,
                    "blend_ratio": blend_ratio,
                    "warmup_complete": float(warmup_complete),
                })
            except Exception as e:  # noqa: BLE001 — intentional broad catch
                logger.warning("log_callback raised (iter %d dropped): %s",
                               iteration + 1, e)

        if (iteration + 1) % 10 == 0:
            recent_sharpe = (
                np.mean(student_sharpe_history[-10:]) if student_sharpe_history else 0.0
            )
            logger.info(
                "Outer iter %d/%d | sharpe=%.3f | reference=%.3f | teacher_r=%.3f | blend=%.2f | warmup=%s",
                iteration + 1,
                outer_iterations,
                recent_sharpe,
                reference_score,
                teacher_reward,
                blend_ratio,
                warmup_complete,
            )

        # Periodic checkpoint. Skip iter 0 so resume doesn't immediately
        # re-save the restored state. last_completed advances only on
        # save success (M4 fix) — if save raises, caller sees prior
        # iteration as the durable frontier.
        _save_ok = True
        if (
            save_callback is not None
            and save_every_n_iters is not None
            and save_every_n_iters > 0
            and (iteration + 1 - start_iteration) % save_every_n_iters == 0
        ):
            try:
                save_callback(iteration + 1, _snapshot_state(iteration))
            except Exception as e:  # noqa: BLE001
                _save_ok = False
                logger.warning("periodic save_callback failed at iter %d: %s",
                               iteration + 1, e)
        if _save_ok:
            last_completed = iteration
        # Record iter duration for pre-iter wall-budget estimator (H1).
        iter_durations.append(time.time() - _iter_start)
        if len(iter_durations) > 20:
            iter_durations.pop(0)

        # Wall-clock budget exceeded — save clean-boundary checkpoint and
        # exit so the SLURM chain can requeue before NYU's <50%-util
        # kill-check fires at 2h.
        if wall_limit_sec is not None and (time.time() - wall_start) >= wall_limit_sec:
            logger.info(
                "Wall limit %.0fs reached at iter %d — saving and exiting early",
                wall_limit_sec, iteration + 1,
            )
            if save_callback is not None:
                try:
                    save_callback(iteration + 1, _snapshot_state(iteration))
                except Exception as e:  # noqa: BLE001
                    logger.error("wall-exit save_callback failed: %s", e)
            early_exit = True
            break

    history["_completed"] = not early_exit and (last_completed + 1 >= outer_iterations)
    history["_last_iteration"] = last_completed + 1
    return history


def _build_teacher_observation(
    device: torch.device,
    curriculum_embedder: CurriculumEmbedder,
    sharpe_history: list[float],
    training_progress: float,
    sortino_history: list[float] | None = None,
    drawdown_history: list[float] | None = None,
    winrate_history: list[float] | None = None,
    return_history: list[float] | None = None,
    volatility_history: list[float] | None = None,
    per_regime_performance: NDArray[np.float64] | None = None,
    per_agent_difficulty: NDArray[np.float64] | None = None,
    config_history: list[NDArray[np.float64]] | None = None,
) -> TeacherObservation:
    """Build the full 200-dim teacher observation from student history.

    Populates ALL fields of TeacherObservation so the teacher can learn
    meaningful curriculum policies based on the student's multi-metric
    performance profile.

    Args:
        sharpe_history: All student episode Sharpe ratios.
        training_progress: Fraction of training complete.
        sortino_history: All student episode Sortino ratios.
        drawdown_history: All student episode max drawdowns.
        winrate_history: All student episode win indicators (0/1).
        return_history: All student episode average returns.
        volatility_history: All student episode return volatilities.
        per_regime_performance: 9-dim (3 regimes x {mean, min, max} Sharpe).
        per_agent_difficulty: 6-dim (Sharpe vs each agent type).
        config_history: Recent config vectors for curriculum embedding.

    Returns:
        Fully populated TeacherObservation.
    """
    obs = TeacherObservation()
    obs.training_progress = training_progress

    def _fill_history(target: NDArray, source: list[float] | None) -> None:
        if source is None or len(source) == 0:
            return
        recent = source[-20:]
        n = len(recent)
        target[-n:] = recent

    _fill_history(obs.student_sharpe_history, sharpe_history)
    _fill_history(obs.student_sortino_history, sortino_history)
    _fill_history(obs.student_drawdown_history, drawdown_history)
    _fill_history(obs.student_winrate_history, winrate_history)
    _fill_history(obs.student_return_history, return_history)
    _fill_history(obs.student_volatility_history, volatility_history)

    if per_regime_performance is not None and len(per_regime_performance) == 9:
        obs.per_regime_performance[:] = per_regime_performance

    if per_agent_difficulty is not None and len(per_agent_difficulty) == 6:
        obs.per_agent_difficulty[:] = per_agent_difficulty

    # Curriculum embedding: simple PCA-like compression of recent configs
    if config_history and len(config_history) >= 2:
        # Project the last 10 configs and average them
        recent_configs = config_history[-10:]
        config_tensor = torch.tensor(np.array(recent_configs), dtype=torch.float32, device=device)
        with torch.no_grad():
            embedding = curriculum_embedder(config_tensor).cpu().numpy()
        obs.curriculum_embedding[:] = embedding

    return obs


def _run_direct_episode(
    env: MultiAssetMarketEnv,
    network: Any,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float,
    device: torch.device,
    student_config: StudentConfig,
    recent_episodes: RecentEpisodes,
) -> dict[str, float]:
    """Trade one live episode with the current policy, then improve it.

    Args:
        env: Market environment for this episode.
        network: Student network.
        optimizer: Optimizer of the student network.
        max_grad_norm: Gradient clipping threshold.
        device: Torch device.
        student_config: Student config for the reported reward.
        recent_episodes: Store of the latest episodes.

    Returns:
        Same metrics as _run_student_episode.
    """
    network.eval()
    lstm_state = network.init_lstm_state(batch_size=1, device=device)

    def policy(obs: NDArray[np.float64]) -> NDArray[np.float64]:
        nonlocal lstm_state
        with torch.no_grad():
            action, lstm_state = network.get_mean_action(
                torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0),
                lstm_state,
            )
        return action.squeeze(0).cpu().numpy().astype(np.float64)

    observations, prices, actions, values = record_episode(env, policy)

    reward_calc = RewardCalculator(
        num_assets=env.config.num_assets,
        dsr_eta=student_config.dsr_eta,
        turnover_penalty=student_config.turnover_penalty,
        drawdown_penalty=student_config.drawdown_penalty,
        drawdown_threshold=student_config.drawdown_threshold,
    )
    reward_calc.reset(initial_value=values[0])
    episode_return = sum(
        reward_calc.compute(portfolio_value=value, current_weights=action)[0]
        for value, action in zip(values[1:], actions, strict=True)
    )

    network.train()
    recent_episodes.add(observations, prices, env.config.fee_rate + HALF_SPREAD)
    direct_update(network, optimizer, recent_episodes.batch(), max_grad_norm)
    return _episode_metrics(list(values[1:] / values[:-1] - 1.0), episode_return)


def _run_student_episode(
    env: MultiAssetMarketEnv,
    network: Any,
    ppo_agent: PPOAgent,
    ppo_config: PPOConfig,
    device: torch.device,
    student_config: StudentConfig | None = None,
    recent_episodes: RecentEpisodes | None = None,
) -> dict[str, float]:
    """Run one full student episode and perform PPO update.

    Args:
        env: Market environment for this episode.
        network: Student network.
        ppo_agent: PPO agent for student updates.
        ppo_config: PPO configuration.
        device: Torch device.
        student_config: Student config for reward shaping overrides.

    Returns:
        Dict with keys: return, sharpe, sortino, max_drawdown, volatility, win_rate.
    """
    if student_config is not None and student_config.algorithm == "direct":
        return _run_direct_episode(
            env,
            network,
            ppo_agent.optimizer,
            student_config.direct_max_grad_norm,
            device,
            student_config,
            recent_episodes or RecentEpisodes(),
        )

    obs_np, info = env.reset()
    lstm_state = network.init_lstm_state(batch_size=1, device=device)
    reward_calc = RewardCalculator(
        num_assets=env.config.num_assets,
        dsr_eta=student_config.dsr_eta if student_config is not None else None,
        turnover_penalty=student_config.turnover_penalty if student_config is not None else None,
        drawdown_penalty=student_config.drawdown_penalty if student_config is not None else None,
        drawdown_threshold=student_config.drawdown_threshold if student_config is not None else None,
    )
    reward_calc.reset(initial_value=info["portfolio_value"])

    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape
    assert obs_shape is not None and act_shape is not None
    obs_dim = obs_shape[0]
    action_dim = act_shape[0]
    lstm_hidden = getattr(network, 'lstm_hidden', 0)
    buffer = RolloutBuffer(env.config.episode_length, obs_dim, action_dim, lstm_hidden_dim=lstm_hidden)

    episode_return = 0.0
    step_returns: list[float] = []
    last_terminated = False
    bootstrap_obs = obs_np  # updated on break; fallback if loop ends naturally

    for _step in range(env.config.episode_length):
        obs_tensor = torch.tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(
            0
        )

        # Capture LSTM state for buffer (before forward pass updates it)
        if lstm_state is not None and hasattr(buffer, 'lstm_hidden_dim') and buffer.lstm_hidden_dim > 0:
            lstm_h_np = lstm_state[0].detach().cpu().numpy().squeeze(0)
            lstm_c_np = lstm_state[1].detach().cpu().numpy().squeeze(0)
        else:
            lstm_h_np = None
            lstm_c_np = None

        with torch.no_grad():
            action, log_prob, _, value, new_lstm_state = network.get_action_and_value(
                obs_tensor, lstm_state
            )

        action_np = action.cpu().numpy().squeeze(0)
        next_obs, _env_reward, terminated, truncated, info = env.step(action_np)

        # Capture prev_value BEFORE compute() overwrites it
        prev_value = reward_calc.prev_value

        reward, _ = reward_calc.compute(
            portfolio_value=info["portfolio_value"],
            current_weights=action_np,
        )

        episode_return += reward

        if prev_value > 0:
            step_ret = (info["portfolio_value"] - prev_value) / prev_value
        else:
            step_ret = 0.0
        step_returns.append(step_ret)

        buffer.add(
            obs=obs_np,
            action=action_np,
            log_prob=log_prob.item(),
            reward=reward,
            terminated=terminated,
            value=value.item(),
            lstm_state=(lstm_h_np, lstm_c_np) if lstm_h_np is not None else None,
        )

        lstm_state = new_lstm_state
        last_terminated = terminated

        if terminated or truncated:
            # Save next_obs for bootstrap BEFORE breaking — obs_np is the
            # pre-step observation; the bootstrap needs V(s') = V(next_obs).
            bootstrap_obs = next_obs
            break

        obs_np = next_obs
        bootstrap_obs = next_obs  # keep in sync for natural loop exit

    # Bootstrap and PPO update
    if last_terminated:
        last_value = 0.0
    else:
        with torch.no_grad():
            last_obs = torch.tensor(
                bootstrap_obs, dtype=torch.float32, device=device
            ).unsqueeze(0)
            last_value = network.get_value(last_obs, lstm_state).item()

    buffer.compute_gae(
        last_value=last_value,
        last_terminated=last_terminated,
        gamma=ppo_config.gamma,
        gae_lambda=ppo_config.gae_lambda,
    )
    ppo_agent.update(buffer)

    return _episode_metrics(step_returns, episode_return)


def _episode_metrics(
    step_returns: list[float], episode_return: float
) -> dict[str, float]:
    """Summarize one episode.

    Args:
        step_returns: Portfolio return of each step.
        episode_return: Total reward of the episode.

    Returns:
        Dict with keys: return, sharpe, sortino, max_drawdown, volatility, win_rate.
    """
    if len(step_returns) > 1:
        returns_arr = np.array(step_returns)
        mean_r = float(np.mean(returns_arr))
        std_r = float(np.std(returns_arr, ddof=1))
        sharpe = mean_r / max(std_r, 1e-8) * np.sqrt(252)

        # Sortino: use mean(downside^2) to avoid blowup on all-positive episodes
        downside = np.minimum(returns_arr, 0.0)
        downside_std = float(np.sqrt(np.mean(downside**2)))
        if downside_std > 1e-8:
            sortino = float(np.clip(
                mean_r / downside_std * np.sqrt(252), -100.0, 100.0
            ))
        else:
            # All positive returns — Sortino is undefined, use Sharpe as proxy
            sortino = sharpe

        # Max drawdown from cumulative returns
        cum_returns = np.cumprod(1.0 + returns_arr)
        running_max = np.maximum.accumulate(cum_returns)
        drawdowns = (running_max - cum_returns) / np.where(running_max > 0, running_max, 1.0)
        max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

        volatility = std_r
        # Step-level win rate: fraction of steps with positive return
        step_win_rate = float(np.mean(returns_arr > 0))
    else:
        sharpe = 0.0
        sortino = 0.0
        max_dd = 0.0
        volatility = 0.0
        step_win_rate = 0.0

    return {
        "return": episode_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "volatility": volatility,
        "win_rate": step_win_rate,
    }


def _blend_configs(
    teacher_config: MarketConfig,
    teacher_agents: list[Any],
    easy_config: MarketConfig,
    easy_agents: list[Any],
    blend_ratio: float,
) -> tuple[MarketConfig, list[Any]]:
    """Blend teacher config with easy config during Phase 2.

    Continuous params are interpolated. When blend_ratio < 0.5,
    easy config agents are used; when >= 0.5, teacher agents are used.

    Source: PLAN Part 6, lines 639-641

    Args:
        teacher_config: Teacher's chosen config.
        teacher_agents: Teacher's chosen agents.
        easy_config: Fixed easy config.
        easy_agents: Fixed easy agents.
        blend_ratio: 0.0 = fully easy, 1.0 = fully teacher.

    Returns:
        Tuple of (blended_config, agents).
    """
    # Interpolate volatilities
    blended_vols = [
        easy_config.volatilities[i] * (1 - blend_ratio)
        + teacher_config.volatilities[i] * blend_ratio
        for i in range(len(teacher_config.volatilities))
    ]

    blended_fee = (
        easy_config.fee_rate * (1 - blend_ratio) + teacher_config.fee_rate * blend_ratio
    )

    # Blend shocks: include teacher shocks scaled by blend_ratio
    # At low blend, reduce shock magnitude; at high blend, use full shocks
    blended_shocks = []
    for shock in teacher_config.shocks:
        blended_shocks.append(Shock(
            timestep=shock.timestep,
            affected_asset_ids=shock.affected_asset_ids,
            magnitude=shock.magnitude * blend_ratio,
            volatility_multiplier=1.0 + (shock.volatility_multiplier - 1.0) * blend_ratio,
            duration_steps=shock.duration_steps,
        ))

    blended_config = MarketConfig(
        num_assets=teacher_config.num_assets,
        episode_length=teacher_config.episode_length,
        tick_size=teacher_config.tick_size,
        fee_rate=blended_fee,
        initial_prices=teacher_config.initial_prices,
        initial_cash=teacher_config.initial_cash,
        drifts=teacher_config.drifts,
        volatilities=blended_vols,
        correlation_matrix=teacher_config.correlation_matrix,
        regime=teacher_config.regime,
        shocks=blended_shocks,
    )

    # Discrete: use teacher's agents when blend_ratio >= 0.5
    agents = teacher_agents if blend_ratio >= 0.5 else easy_agents

    return blended_config, agents


# ---------------------------------------------------------------------------
# GPU episode runner
# ---------------------------------------------------------------------------


def _run_student_episode_gpu(
    env: VectorizedMarketEnv,
    network: Any,
    ppo_agent: PPOAgent,
    ppo_config: PPOConfig,
    device: torch.device,
    student_config: StudentConfig | None = None,
    wall_deadline: float | None = None,
) -> dict[str, float]:
    """Run student episodes on GPU via VectorizedMarketEnv.

    Runs batch_size parallel episodes, collects rollout data, performs
    PPO update, and returns MEAN metrics across all episodes.

    The teacher sees mean(sharpe) across batch_size episodes — this gives
    ~45x lower variance than the single-episode CPU path.

    Args:
        env: GPU-vectorized market environment.
        network: Student network (AssetTemporalTransformer).
        ppo_agent: PPO agent for student updates.
        ppo_config: PPO configuration.
        device: Torch device.
        student_config: Student config for reward shaping overrides.

    Returns:
        Dict with keys: return, sharpe, sortino, max_drawdown, volatility, win_rate.
        All values are MEANS across the batch_size parallel episodes.
    """
    batch_size = env.batch_size
    obs = env.reset()  # (B, 769)

    # LSTM state for all envs
    lstm_state = network.init_lstm_state(batch_size=batch_size, device=device)

    # Rollout storage on GPU
    episode_length = env.episode_length
    obs_dim = obs.shape[1]
    action_dim = env.num_assets + 1  # portfolio weights (assets + cash)

    # Per-env episode tracking
    episode_returns = torch.zeros(batch_size, device=device)
    step_returns_list: list[torch.Tensor] = []

    # Rollout buffer — store on GPU, process in BPTT windows
    seq_len = getattr(ppo_config, 'seq_len', 128)
    buffer_obs = torch.zeros(episode_length, batch_size, obs_dim, device=device)
    buffer_actions = torch.zeros(episode_length, batch_size, action_dim, device=device)
    buffer_log_probs = torch.zeros(episode_length, batch_size, device=device)
    buffer_rewards = torch.zeros(episode_length, batch_size, device=device)
    buffer_values = torch.zeros(episode_length, batch_size, device=device)
    buffer_terminated = torch.zeros(episode_length, batch_size, device=device)

    actual_steps = 0

    for step in range(episode_length):
        # Student forward pass (batched across all envs)
        with torch.no_grad():
            action, log_prob, _, value, new_lstm_state = network.get_action_and_value(
                obs, lstm_state,
            )

        # Step environment (all envs in parallel)
        next_obs, rewards, terminated, truncated, info = env.step(action)

        # Store in buffer
        buffer_obs[step] = obs
        buffer_actions[step] = action
        buffer_log_probs[step] = log_prob
        buffer_rewards[step] = rewards
        buffer_values[step] = value.squeeze(-1) if value.dim() > 1 else value
        buffer_terminated[step] = terminated.float()

        # Track episode metrics
        episode_returns += rewards

        # Per-step returns for Sharpe computation
        step_ret = torch.where(
            env.prev_portfolio_values > 0,
            (env.portfolio_values - env.prev_portfolio_values) / env.prev_portfolio_values,
            torch.zeros_like(env.portfolio_values),
        )
        step_returns_list.append(step_ret)

        # Detach LSTM state at BPTT boundaries
        if (step + 1) % seq_len == 0 and new_lstm_state is not None:
            lstm_state = (
                new_lstm_state[0].detach(),
                new_lstm_state[1].detach(),
            )
        else:
            lstm_state = new_lstm_state

        obs = next_obs
        actual_steps = step + 1

        # Check if ALL envs are done
        done = terminated | truncated
        if done.all():
            break

        # Wall-clock exit INSIDE the env-step loop. SLURM TIMEOUT fires
        # SIGKILL on the whole process group once --time hits, so the
        # outer-loop's end-of-iter wall-check never runs if a single
        # iteration is longer than the budget (see job 6473809: zero
        # outer iters completed in 1h50m). Checking every 20 steps caps
        # overhead at ~50 ns / step from one time.time() call, while
        # leaving enough grace for the PPO update + checkpoint flush
        # after we break out.
        if wall_deadline is not None and (step % 20 == 19):
            if time.time() >= wall_deadline:
                logger.info(
                    "Wall deadline reached mid-episode at step %d — "
                    "breaking early to save checkpoint",
                    step + 1,
                )
                break

    # --- GAE computation on GPU ---
    with torch.no_grad():
        last_value = network.get_value(obs, lstm_state).squeeze(-1)
        # For terminated envs, bootstrap value is 0
        last_value = torch.where(
            buffer_terminated[actual_steps - 1].bool(),
            torch.zeros_like(last_value),
            last_value,
        )

    # Compute advantages via GAE (vectorized across batch)
    advantages = torch.zeros(actual_steps, batch_size, device=device)
    last_gae = torch.zeros(batch_size, device=device)

    for t in reversed(range(actual_steps)):
        if t == actual_steps - 1:
            next_non_terminal = 1.0 - buffer_terminated[t]
            next_value = last_value
        else:
            # terminateds[t] = 1 means step t ended the episode.
            # Matches CPU ppo.py compute_gae: next_non_terminal = 1 - terminateds[t]
            next_non_terminal = 1.0 - buffer_terminated[t]
            next_value = buffer_values[t + 1]

        delta = buffer_rewards[t] + ppo_config.gamma * next_value * next_non_terminal - buffer_values[t]
        last_gae = delta + ppo_config.gamma * ppo_config.gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + buffer_values[:actual_steps]

    # --- PPO update using GPU tensors ---
    # Flatten (steps, batch) → (steps * batch,) for PPO
    flat_obs = buffer_obs[:actual_steps].reshape(-1, obs_dim)
    flat_actions = buffer_actions[:actual_steps].reshape(-1, action_dim)
    flat_log_probs = buffer_log_probs[:actual_steps].reshape(-1)
    flat_advantages = advantages.reshape(-1)
    flat_returns = returns.reshape(-1)

    ppo_agent.update_from_gpu(
        flat_obs, flat_actions, flat_log_probs, flat_advantages, flat_returns,
    )

    # --- Compute mean episode metrics across batch ---
    if step_returns_list:
        step_returns_tensor = torch.stack(step_returns_list, dim=0)  # (steps, B)

        # Per-env Sharpe
        mean_r = step_returns_tensor.mean(dim=0)  # (B,)
        std_r = step_returns_tensor.std(dim=0, correction=1)  # (B,)
        per_env_sharpe = mean_r / std_r.clamp(min=1e-8) * np.sqrt(252)

        # Per-env Sortino
        downside = torch.clamp(step_returns_tensor, max=0)
        downside_std = torch.sqrt((downside ** 2).mean(dim=0))
        per_env_sortino = torch.where(
            downside_std > 1e-8,
            mean_r / downside_std * np.sqrt(252),
            per_env_sharpe,
        )

        # Per-env max drawdown
        cum_returns = torch.cumprod(1.0 + step_returns_tensor, dim=0)
        running_max = torch.cummax(cum_returns, dim=0).values
        drawdowns = (running_max - cum_returns) / running_max.clamp(min=1e-12)
        per_env_max_dd = drawdowns.max(dim=0).values

        # Per-env volatility and win rate
        per_env_vol = std_r
        per_env_win_rate = (step_returns_tensor > 0).float().mean(dim=0)

        # Single GPU→CPU sync: stack all per-env means then transfer once.
        # Prior version called .item() six separate times which forced six
        # independent GPU syncs per outer iteration.
        metrics_tensor = torch.stack([
            per_env_sharpe.mean(),
            per_env_sortino.clamp(-100, 100).mean(),
            per_env_max_dd.mean(),
            per_env_vol.mean(),
            per_env_win_rate.mean(),
            episode_returns.mean(),
        ])
        (
            mean_sharpe,
            mean_sortino,
            mean_max_dd,
            mean_vol,
            mean_win_rate,
            mean_return,
        ) = metrics_tensor.cpu().tolist()
    else:
        mean_sharpe = 0.0
        mean_sortino = 0.0
        mean_max_dd = 0.0
        mean_vol = 0.0
        mean_win_rate = 0.0
        mean_return = 0.0

    return {
        "return": mean_return,
        "sharpe": mean_sharpe,
        "sortino": mean_sortino,
        "max_drawdown": mean_max_dd,
        "volatility": mean_vol,
        "win_rate": mean_win_rate,
    }
