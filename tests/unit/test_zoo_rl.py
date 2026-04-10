"""Tests for v2 RL zoo agents: network, wrapper, training, registry integration.

Gate: RL zoo agents produce valid actions, train without crash,
and registry correctly switches between v1 and v2 based on rl_enabled.

Source: PLAN Part 3-4, Phase 3
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atsm.core.types import (
    AgentConfig,
    AgentType,
    MarketMakerParams,
    MomentumParams,
    NoiseParams,
    ZOO_OBS_DIM,
)


class TestZooRLNetwork:
    """ZooRLNetwork produces valid outputs."""

    def test_forward_shapes(self) -> None:
        """Forward pass produces correct output shapes."""
        from atsm.agents.zoo.rl_wrapper import ZooRLNetwork

        net = ZooRLNetwork(obs_dim=ZOO_OBS_DIM, hidden_dim=64)
        obs = torch.randn(4, ZOO_OBS_DIM)
        logits, price_mean, size_mean, value = net(obs)

        assert logits.shape == (4, 3)  # default 3 action types
        assert price_mean.shape == (4, 1)
        assert size_mean.shape == (4, 1)
        assert value.shape == (4, 1)

    def test_forward_shapes_6_actions(self) -> None:
        """Forward pass with 6 action types (manipulator) produces correct shapes."""
        from atsm.agents.zoo.rl_wrapper import ZooRLNetwork

        net = ZooRLNetwork(obs_dim=ZOO_OBS_DIM, hidden_dim=64, action_types=6)
        obs = torch.randn(4, ZOO_OBS_DIM)
        logits, price_mean, size_mean, value = net(obs)

        assert logits.shape == (4, 6)
        assert price_mean.shape == (4, 1)
        assert size_mean.shape == (4, 1)
        assert value.shape == (4, 1)

    def test_get_action_and_value(self) -> None:
        """Sampling produces valid 5-tuple (PPOAgent compatible)."""
        from atsm.agents.zoo.rl_wrapper import ZooRLNetwork

        net = ZooRLNetwork()
        obs = torch.randn(2, ZOO_OBS_DIM)
        action, log_prob, entropy, value, lstm_state = net.get_action_and_value(obs)

        assert action.shape == (2, 3)  # [type, squashed_price, squashed_size]
        assert log_prob.shape == (2,)
        assert entropy.shape == (2,)
        assert value.shape == (2,)
        assert lstm_state is None  # no LSTM for zoo agents

    def test_action_type_valid(self) -> None:
        """Action type is in {0, 1, 2}."""
        from atsm.agents.zoo.rl_wrapper import ZooRLNetwork

        net = ZooRLNetwork()
        obs = torch.randn(100, ZOO_OBS_DIM)
        action, _, _, _, _ = net.get_action_and_value(obs)
        types = action[:, 0].long()
        assert torch.all(types >= 0)
        assert torch.all(types <= 2)

    def test_evaluate_existing_actions(self) -> None:
        """Can evaluate log_prob of pre-specified POST-squash actions."""
        from atsm.agents.zoo.rl_wrapper import ZooRLNetwork

        net = ZooRLNetwork()
        obs = torch.randn(4, ZOO_OBS_DIM)
        # POST-squash actions: price in [-1,1] (tanh), size in [0,1] (sigmoid)
        existing_actions = torch.tensor([
            [0.0, 0.3, 0.5],
            [1.0, -0.2, 0.7],
            [2.0, 0.8, 0.3],
            [1.0, 0.0, 0.5],
        ])
        _, log_prob, entropy, value, _ = net.get_action_and_value(obs, existing_actions)
        assert log_prob.shape == (4,)
        assert torch.all(torch.isfinite(log_prob))

    def test_get_value_only(self) -> None:
        """get_value returns scalar per batch element."""
        from atsm.agents.zoo.rl_wrapper import ZooRLNetwork

        net = ZooRLNetwork()
        obs = torch.randn(3, ZOO_OBS_DIM)
        value = net.get_value(obs)
        assert value.shape == (3,)


class TestRLZooAgent:
    """RLZooAgent wrapper produces valid orders."""

    def _make_agent(self) -> "RLZooAgent":
        from atsm.agents.zoo.rl_wrapper import RLZooAgent

        config = AgentConfig(
            agent_type=AgentType.MARKET_MAKER,
            count=1,
            rl_enabled=True,
            aggressiveness=1.0,
            params=MarketMakerParams(),
        )
        return RLZooAgent(
            agent_id=0,
            agent_type=AgentType.MARKET_MAKER,
            config=config,
            seed=42,
        )

    def test_produces_orders(self) -> None:
        """Agent produces 0 or 1 orders per step."""
        agent = self._make_agent()
        agent.reset()

        obs = np.random.randn(ZOO_OBS_DIM).astype(np.float64)
        obs[20:70] = 100.0 + np.cumsum(np.random.randn(50) * 0.2)
        obs[0] = obs[69] - 0.05
        obs[10] = obs[69] + 0.05

        agent.observe(obs)
        orders = agent.act()
        assert isinstance(orders, list)
        assert len(orders) <= 1

    def test_stores_last_action_info(self) -> None:
        """Stores obs, action, log_prob, value for PPO training."""
        agent = self._make_agent()
        agent.reset()

        obs = np.random.randn(ZOO_OBS_DIM).astype(np.float64)
        obs[20:70] = 100.0
        obs[0] = 99.95
        obs[10] = 100.05

        agent.observe(obs)
        agent.act()

        assert agent._last_obs is not None
        assert agent._last_action is not None
        assert isinstance(agent._last_log_prob, float)
        assert isinstance(agent._last_value, float)

    def test_reset_clears_state(self) -> None:
        """Reset clears RL-specific state."""
        agent = self._make_agent()
        obs = np.random.randn(ZOO_OBS_DIM).astype(np.float64)
        obs[20:70] = 100.0
        agent.observe(obs)
        agent.act()

        agent.reset()
        assert agent._last_obs is None
        assert agent._last_action is None


class TestZooReward:
    """compute_zoo_reward returns sensible values per agent type."""

    def test_market_maker_inventory_penalty(self) -> None:
        """MM reward decreases with higher inventory."""
        from atsm.training.zoo_training import compute_zoo_reward

        r_low = compute_zoo_reward(
            AgentType.MARKET_MAKER, pnl_delta=0.1,
            inventory=10.0, max_inventory=100.0,
            fill_rate=0.5, cancel_rate=0.0,
        )
        r_high = compute_zoo_reward(
            AgentType.MARKET_MAKER, pnl_delta=0.1,
            inventory=90.0, max_inventory=100.0,
            fill_rate=0.5, cancel_rate=0.0,
        )
        assert r_low > r_high

    def test_market_maker_fill_bonus(self) -> None:
        """MM spread_income increases with fill rate at non-zero offset."""
        from atsm.training.zoo_training import compute_zoo_reward

        # At price_offset=2 ticks: spread_income = 2 * fill_rate * 0.20
        r_low_fill = compute_zoo_reward(
            AgentType.MARKET_MAKER, pnl_delta=0.0,
            inventory=0, max_inventory=100, fill_rate=0.1, cancel_rate=0,
            price_offset=2.0,
        )
        r_high_fill = compute_zoo_reward(
            AgentType.MARKET_MAKER, pnl_delta=0.0,
            inventory=0, max_inventory=100, fill_rate=0.9, cancel_rate=0,
            price_offset=2.0,
        )
        assert r_high_fill > r_low_fill

    def test_momentum_trend_bonus(self) -> None:
        """Momentum gets bonus when position aligns with trend."""
        from atsm.training.zoo_training import compute_zoo_reward

        # Long position + positive trend = bonus
        r_aligned = compute_zoo_reward(
            AgentType.MOMENTUM, pnl_delta=0.1,
            inventory=10, max_inventory=100,
            fill_rate=0, cancel_rate=0,
            trend_signal=2.0, position_sign=1.0,
        )
        # Long position + negative trend = no bonus
        r_misaligned = compute_zoo_reward(
            AgentType.MOMENTUM, pnl_delta=0.1,
            inventory=10, max_inventory=100,
            fill_rate=0, cancel_rate=0,
            trend_signal=-2.0, position_sign=1.0,
        )
        assert r_aligned > r_misaligned

    def test_mean_reversion_hold_penalty(self) -> None:
        """Mean reversion penalizes long holding times."""
        from atsm.training.zoo_training import compute_zoo_reward

        r_short_hold = compute_zoo_reward(
            AgentType.MEAN_REVERSION, pnl_delta=0.1,
            inventory=0, max_inventory=100,
            fill_rate=0, cancel_rate=0, hold_time=10.0,
        )
        r_long_hold = compute_zoo_reward(
            AgentType.MEAN_REVERSION, pnl_delta=0.1,
            inventory=0, max_inventory=100,
            fill_rate=0, cancel_rate=0, hold_time=200.0,
        )
        assert r_short_hold > r_long_hold

    def test_manipulator_cancel_bonus(self) -> None:
        """Manipulator gets bonus for high cancel rate (spoofing)."""
        from atsm.training.zoo_training import compute_zoo_reward

        # Manipulator reward uses per-step immediate signal:
        # did_cancel_with_spoofs=True gives +0.50, did_spoof=True gives +0.05
        r_no_cancel = compute_zoo_reward(
            AgentType.MANIPULATOR, pnl_delta=0.1,
            inventory=0, max_inventory=100,
            fill_rate=0, cancel_rate=0.0,
            did_cancel_with_spoofs=False, did_spoof=False,
        )
        r_cancel = compute_zoo_reward(
            AgentType.MANIPULATOR, pnl_delta=0.1,
            inventory=0, max_inventory=100,
            fill_rate=0, cancel_rate=0.0,
            did_cancel_with_spoofs=True, did_spoof=False,
        )
        assert r_cancel > r_no_cancel
        assert r_cancel - r_no_cancel == 0.50

    def test_all_rewards_are_distinct(self) -> None:
        """Each agent type produces a different reward for the same inputs."""
        from atsm.training.zoo_training import compute_zoo_reward

        kwargs = dict(pnl_delta=0.1, inventory=50.0, max_inventory=100.0,
                      fill_rate=0.5, cancel_rate=0.5, hold_time=100.0,
                      trend_signal=1.0, position_sign=1.0)
        rewards = {
            at: compute_zoo_reward(at, **kwargs)
            for at in [AgentType.MARKET_MAKER, AgentType.MOMENTUM,
                       AgentType.MEAN_REVERSION, AgentType.MANIPULATOR]
        }
        # At least 3 of 4 should be different
        unique_rewards = len(set(f"{r:.6f}" for r in rewards.values()))
        assert unique_rewards >= 3, f"Too many identical rewards: {rewards}"


class TestConvergence:
    """check_convergence uses correct criteria per agent type."""

    def test_mm_converges(self) -> None:
        """Market maker converges with low inventory and high fill rate."""
        from atsm.training.zoo_training import check_convergence

        converged, _ = check_convergence(AgentType.MARKET_MAKER, {
            "mean_abs_inventory": 30.0,
            "max_inventory": 100.0,
            "fill_rate": 0.4,
        })
        assert converged is True

    def test_mm_not_converged(self) -> None:
        """Market maker doesn't converge with high inventory."""
        from atsm.training.zoo_training import check_convergence

        converged, _ = check_convergence(AgentType.MARKET_MAKER, {
            "mean_abs_inventory": 80.0,
            "max_inventory": 100.0,
            "fill_rate": 0.1,
        })
        assert converged is False

    def test_momentum_converges(self) -> None:
        """Momentum converges with freq ratio in [0.5, 2.0]."""
        from atsm.training.zoo_training import check_convergence

        converged, _ = check_convergence(AgentType.MOMENTUM, {
            "trade_frequency_ratio": 1.0,
        })
        assert converged is True

    def test_manipulator_converges(self) -> None:
        """Manipulator converges with high cancel rate."""
        from atsm.training.zoo_training import check_convergence

        converged, _ = check_convergence(AgentType.MANIPULATOR, {
            "cancel_rate": 0.5,
        })
        assert converged is True


class TestTrainZooAgent:
    """train_zoo_agent runs without crash."""

    def test_trains_market_maker(self) -> None:
        """Training loop runs to completion for market maker."""
        from atsm.training.zoo_training import train_zoo_agent

        config = AgentConfig(
            agent_type=AgentType.MARKET_MAKER,
            count=1,
            rl_enabled=True,
            params=MarketMakerParams(),
        )
        network, history = train_zoo_agent(
            agent_type=AgentType.MARKET_MAKER,
            config=config,
            total_steps=100,
            max_steps=200,
            eval_interval=100,
            seed=42,
        )

        assert network is not None
        assert len(history["reward"]) > 0

    def test_ppo_update_fires(self) -> None:
        """Training with enough steps triggers PPO update without crash.

        This verifies the 5-tuple return from ZooRLNetwork is compatible
        with PPOAgent.update() — the critical fix.
        """
        from atsm.core.types import PPOConfig
        from atsm.training.zoo_training import train_zoo_agent

        config = AgentConfig(
            agent_type=AgentType.MARKET_MAKER,
            count=1,
            rl_enabled=True,
            params=MarketMakerParams(),
        )
        ppo_config = PPOConfig(
            rollout_length=32,  # small buffer so update fires quickly
            num_minibatches=2,
            update_epochs=2,
        )
        network, history = train_zoo_agent(
            agent_type=AgentType.MARKET_MAKER,
            config=config,
            ppo_config=ppo_config,
            total_steps=50,
            max_steps=100,
            eval_interval=50,
            seed=42,
        )
        # If we get here without crash, the 5-tuple unpack works.
        # GPU path batches metrics — history may have fewer entries than steps.
        assert len(history["reward"]) > 0

    def test_trains_momentum(self) -> None:
        """Training loop runs for momentum."""
        from atsm.training.zoo_training import train_zoo_agent

        config = AgentConfig(
            agent_type=AgentType.MOMENTUM,
            count=1,
            rl_enabled=True,
            params=MomentumParams(),
        )
        network, history = train_zoo_agent(
            agent_type=AgentType.MOMENTUM,
            config=config,
            total_steps=100,
            max_steps=200,
            eval_interval=100,
            seed=42,
        )
        assert network is not None


class TestTrainAllZoo:
    """train_all_zoo_agents handles multiple agent types."""

    def test_trains_only_rl_enabled(self) -> None:
        """Only trains agents with rl_enabled=True."""
        from atsm.training.zoo_training import train_all_zoo_agents

        configs = [
            AgentConfig(agent_type=AgentType.MARKET_MAKER, count=1,
                        rl_enabled=True, params=MarketMakerParams()),
            AgentConfig(agent_type=AgentType.NOISE, count=2,
                        rl_enabled=False, params=NoiseParams()),
            AgentConfig(agent_type=AgentType.MOMENTUM, count=1,
                        rl_enabled=True, params=MomentumParams()),
        ]
        networks = train_all_zoo_agents(
            configs, total_steps=50, max_steps=100, eval_interval=50,
        )
        assert AgentType.MARKET_MAKER in networks
        assert AgentType.MOMENTUM in networks
        assert AgentType.NOISE not in networks


class TestRegistryRLSwitch:
    """Registry correctly switches between v1 and v2."""

    def test_rule_based_without_networks(self) -> None:
        """Without trained networks, all agents are rule-based."""
        import atsm.agents.zoo  # noqa: F401
        from atsm.core.registry import create_population

        configs = [
            AgentConfig(agent_type=AgentType.MARKET_MAKER, count=1,
                        rl_enabled=True, params=MarketMakerParams()),
            AgentConfig(agent_type=AgentType.NOISE, count=1,
                        rl_enabled=False, params=NoiseParams()),
        ]
        agents = create_population(configs, trained_networks=None)
        assert len(agents) == 2
        # Without networks, even rl_enabled agents are rule-based
        from atsm.agents.zoo.rl_wrapper import RLZooAgent
        assert not isinstance(agents[0], RLZooAgent)

    def test_rl_with_networks(self) -> None:
        """With trained networks, rl_enabled agents use RLZooAgent."""
        import atsm.agents.zoo  # noqa: F401
        from atsm.agents.zoo.rl_wrapper import MarketMakerRLNetwork, RLZooAgent
        from atsm.core.registry import create_population

        networks = {AgentType.MARKET_MAKER: MarketMakerRLNetwork()}
        configs = [
            AgentConfig(agent_type=AgentType.MARKET_MAKER, count=2,
                        rl_enabled=True, params=MarketMakerParams()),
            AgentConfig(agent_type=AgentType.NOISE, count=1,
                        rl_enabled=False, params=NoiseParams()),
        ]
        agents = create_population(configs, trained_networks=networks)
        assert len(agents) == 3
        assert isinstance(agents[0], RLZooAgent)
        assert isinstance(agents[1], RLZooAgent)
        assert not isinstance(agents[2], RLZooAgent)
