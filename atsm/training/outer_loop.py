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
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.agents.student.reward import RewardCalculator
from atsm.agents.teacher.config_validator import (
    get_easy_config,
    validate_teacher_config,
)
from atsm.agents.teacher.ppo_teacher import PPOTeacherNetwork
from atsm.agents.teacher.reward import TeacherRewardCalculator
from atsm.core.constants import (
    BLEND_INCREMENT,
    BLEND_INITIAL_RATIO,
    WARMUP_SHARPE_THRESHOLD,
)
from atsm.core.types import MarketConfig, PPOConfig, TeacherObservation
from atsm.envs.market_env import MultiAssetMarketEnv
from atsm.training.ppo import PPOAgent, RolloutBuffer

logger = logging.getLogger(__name__)


def train_outer_loop(
    student_network: Any,
    teacher_network: PPOTeacherNetwork | None = None,
    base_config: MarketConfig | None = None,
    student_ppo_config: PPOConfig | None = None,
    teacher_ppo_config: PPOConfig | None = None,
    outer_iterations: int = 5000,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Run the teacher-student co-training outer loop.

    Args:
        student_network: Student network (AssetTemporalTransformer).
        teacher_network: PPO teacher network. If None, uses random config.
        base_config: Base market config for defaults.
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
            lr=3e-4,
            clip_eps=0.2,
            entropy_coeff=0.05,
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

    # Reward calculators
    teacher_reward_calc = TeacherRewardCalculator()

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

    # History
    history: dict[str, list[float]] = {
        "student_sharpe": [],
        "student_return": [],
        "teacher_reward": [],
        "blend_ratio": [],
        "warmup_complete": [],
    }

    easy_config, easy_agents = get_easy_config()

    for iteration in range(outer_iterations):
        training_progress = iteration / max(outer_iterations, 1)

        # --- Step 1: Build teacher observation ---
        teacher_obs = _build_teacher_observation(
            student_sharpe_history, training_progress
        )
        teacher_obs_flat = teacher_obs.flatten()

        # --- Step 2: Select market config ---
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
        env = MultiAssetMarketEnv(
            config=market_config,
            agent_configs=agent_configs,
            seed=seed + iteration,
        )

        episode_return, episode_sharpe = _run_student_episode(
            env=env,
            network=student_network,
            ppo_agent=student_agent,
            ppo_config=student_ppo_config,
            device=device,
        )

        student_sharpe_history.append(episode_sharpe)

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
        )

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

        # --- Step 5: Check warmup transition ---
        if not warmup_complete and len(student_sharpe_history) >= 20:
            rolling_sharpe = float(np.mean(student_sharpe_history[-20:]))
            if rolling_sharpe > WARMUP_SHARPE_THRESHOLD:
                warmup_complete = True
                logger.info(
                    "Warmup complete at iteration %d (rolling Sharpe=%.3f)",
                    iteration,
                    rolling_sharpe,
                )

        # --- Log ---
        history["student_sharpe"].append(episode_sharpe)
        history["student_return"].append(episode_return)
        history["teacher_reward"].append(teacher_reward)
        history["blend_ratio"].append(blend_ratio)
        history["warmup_complete"].append(float(warmup_complete))

        if (iteration + 1) % 10 == 0:
            recent_sharpe = (
                np.mean(student_sharpe_history[-10:]) if student_sharpe_history else 0.0
            )
            logger.info(
                "Outer iter %d/%d | sharpe=%.3f | teacher_r=%.3f | blend=%.2f | warmup=%s",
                iteration + 1,
                outer_iterations,
                recent_sharpe,
                teacher_reward,
                blend_ratio,
                warmup_complete,
            )

    return history


def _build_teacher_observation(
    sharpe_history: list[float],
    training_progress: float,
) -> TeacherObservation:
    """Build the 200-dim teacher observation from student history.

    Args:
        sharpe_history: All student episode Sharpe ratios.
        training_progress: Fraction of training complete.

    Returns:
        TeacherObservation with fields populated from history.
    """
    obs = TeacherObservation()
    obs.training_progress = training_progress

    if len(sharpe_history) >= 20:
        recent = sharpe_history[-20:]
        obs.student_sharpe_history[:] = recent
    elif sharpe_history:
        n = len(sharpe_history)
        obs.student_sharpe_history[-n:] = sharpe_history

    return obs


def _run_student_episode(
    env: MultiAssetMarketEnv,
    network: Any,
    ppo_agent: PPOAgent,
    ppo_config: PPOConfig,
    device: torch.device,
) -> tuple[float, float]:
    """Run one full student episode and perform PPO update.

    Args:
        env: Market environment for this episode.
        network: Student network.
        ppo_agent: PPO agent for student updates.
        ppo_config: PPO configuration.
        device: Torch device.

    Returns:
        Tuple of (episode_return, episode_sharpe).
    """
    obs_np, info = env.reset()
    lstm_state = network.init_lstm_state(batch_size=1, device=device)
    reward_calc = RewardCalculator(num_assets=env.config.num_assets)
    reward_calc.reset(initial_value=info["portfolio_value"])

    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape
    assert obs_shape is not None and act_shape is not None
    obs_dim = obs_shape[0]
    action_dim = act_shape[0]
    buffer = RolloutBuffer(env.config.episode_length, obs_dim, action_dim)

    episode_return = 0.0
    step_returns: list[float] = []
    last_terminated = False

    for _step in range(env.config.episode_length):
        obs_tensor = torch.tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(
            0
        )

        with torch.no_grad():
            action, log_prob, _, value, new_lstm_state = network.get_action_and_value(
                obs_tensor, lstm_state
            )

        action_np = action.cpu().numpy().squeeze(0)
        next_obs, _env_reward, terminated, truncated, info = env.step(action_np)

        reward, _ = reward_calc.compute(
            portfolio_value=info["portfolio_value"],
            current_weights=action_np,
        )

        episode_return += reward

        if reward_calc.prev_value > 0:
            step_ret = (
                info["portfolio_value"] - reward_calc.prev_value
            ) / reward_calc.prev_value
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
        )

        lstm_state = new_lstm_state
        last_terminated = terminated

        if terminated or truncated:
            break

        obs_np = next_obs

    # Bootstrap and PPO update
    if last_terminated:
        last_value = 0.0
    else:
        with torch.no_grad():
            last_obs = torch.tensor(
                obs_np, dtype=torch.float32, device=device
            ).unsqueeze(0)
            last_value = network.get_value(last_obs, lstm_state).item()

    buffer.compute_gae(
        last_value=last_value,
        last_terminated=last_terminated,
        gamma=ppo_config.gamma,
        gae_lambda=ppo_config.gae_lambda,
    )
    ppo_agent.update(buffer)

    # Compute episode Sharpe
    if len(step_returns) > 1:
        returns_arr = np.array(step_returns)
        mean_r = float(np.mean(returns_arr))
        std_r = float(np.std(returns_arr))
        sharpe = mean_r / max(std_r, 1e-8) * np.sqrt(252)
    else:
        sharpe = 0.0

    return episode_return, sharpe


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
    )

    # Discrete: use teacher's agents when blend_ratio >= 0.5
    agents = teacher_agents if blend_ratio >= 0.5 else easy_agents

    return blended_config, agents
