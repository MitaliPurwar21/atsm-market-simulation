"""Tests for evaluation module: metrics, baselines, stress scenarios.

Step 29 Gate 10: Metrics match hand-calculated values.
Step 30 Gate: All baselines run to completion.
Step 31 Gate: All stress environments constructable.

Source: PLAN Part 14, Steps 29-31
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from atsm.core.types import (
    PER_ASSET_L2_BOOK,
    AgentConfig,
    EpisodeMetrics,
    MarketConfig,
)


# ===========================================================================
# Step 29: Metrics — GATE 10: Metrics match hand-calculated values
# ===========================================================================


class TestAnnualizedSharpe:
    """Sharpe = mean(r) / std(r) * sqrt(252)."""

    def test_known_values(self) -> None:
        """Hand-calculated: returns [0.01, 0.02, 0.03] -> mean=0.02, std(ddof=1)."""
        from atsm.core.constants import RISK_FREE_RATE
        from atsm.evaluation.metrics import annualized_sharpe

        returns = np.array([0.01, 0.02, 0.03])
        mean_r = 0.02 - RISK_FREE_RATE
        std_r = float(np.std(returns, ddof=1))
        expected = mean_r / std_r * math.sqrt(252)
        result = annualized_sharpe(returns)
        assert abs(result - expected) < 1e-6, f"Expected {expected}, got {result}"

    def test_constant_returns(self) -> None:
        """Zero std -> Sharpe = 0."""
        from atsm.evaluation.metrics import annualized_sharpe

        returns = np.array([0.01, 0.01, 0.01, 0.01])
        assert annualized_sharpe(returns) == 0.0

    def test_empty_returns(self) -> None:
        """Empty array -> 0."""
        from atsm.evaluation.metrics import annualized_sharpe

        assert annualized_sharpe(np.array([])) == 0.0

    def test_negative_sharpe(self) -> None:
        """Negative mean returns -> negative Sharpe."""
        from atsm.evaluation.metrics import annualized_sharpe

        returns = np.array([-0.01, -0.02, -0.03])
        assert annualized_sharpe(returns) < 0.0

    def test_single_return(self) -> None:
        """Single return -> fewer than 2 values -> 0."""
        from atsm.evaluation.metrics import annualized_sharpe

        assert annualized_sharpe(np.array([0.05])) == 0.0


class TestAnnualizedSortino:
    """Sortino = mean(r) / downside_std * sqrt(252)."""

    def test_no_downside(self) -> None:
        """All positive returns -> downside std = 0 -> Sortino = 0."""
        from atsm.evaluation.metrics import annualized_sortino

        returns = np.array([0.01, 0.02, 0.03])
        # No returns below MAR=0, so downside_std=0 -> return 0
        assert annualized_sortino(returns) == 0.0

    def test_all_negative(self) -> None:
        """All negative -> Sortino is negative."""
        from atsm.evaluation.metrics import annualized_sortino

        returns = np.array([-0.01, -0.02, -0.03])
        result = annualized_sortino(returns)
        assert result < 0.0

    def test_mixed_returns_hand_calculated(self) -> None:
        """Hand-calculated with mixed returns and MAR=0, using ddof=1."""
        from atsm.evaluation.metrics import annualized_sortino

        returns = np.array([0.03, -0.01, 0.02, -0.02, 0.01])
        mar = 0.0
        mean_r = float(np.mean(returns)) - mar
        downside = np.minimum(returns - mar, 0.0)
        n = len(returns)
        downside_std = float(np.sqrt(np.sum(downside**2) / (n - 1)))
        expected = mean_r / downside_std * math.sqrt(252)
        result = annualized_sortino(returns, mar=mar)
        assert abs(result - expected) < 1e-6

    def test_nonzero_mar(self) -> None:
        """Sortino with non-zero MAR shifts what counts as downside."""
        from atsm.evaluation.metrics import annualized_sortino

        returns = np.array([0.03, 0.01, 0.02, -0.01, 0.005])
        mar = 0.015
        mean_r = float(np.mean(returns)) - mar
        downside = np.minimum(returns - mar, 0.0)
        n = len(returns)
        downside_std = float(np.sqrt(np.sum(downside**2) / (n - 1)))
        expected = mean_r / downside_std * math.sqrt(252)
        result = annualized_sortino(returns, mar=mar)
        assert abs(result - expected) < 1e-6

    def test_empty_returns(self) -> None:
        """Empty -> 0."""
        from atsm.evaluation.metrics import annualized_sortino

        assert annualized_sortino(np.array([])) == 0.0


class TestMaxDrawdown:
    """Max drawdown = max (peak - value) / peak."""

    def test_known_drawdown(self) -> None:
        """Values [100, 120, 90, 110] -> peak=120, trough=90, dd=25%."""
        from atsm.evaluation.metrics import max_drawdown

        values = np.array([100.0, 120.0, 90.0, 110.0])
        expected = (120.0 - 90.0) / 120.0  # 0.25
        result = max_drawdown(values)
        assert abs(result - expected) < 1e-6

    def test_monotone_increasing(self) -> None:
        """Always going up -> drawdown = 0."""
        from atsm.evaluation.metrics import max_drawdown

        values = np.array([100.0, 110.0, 120.0, 130.0])
        assert max_drawdown(values) == 0.0

    def test_monotone_decreasing(self) -> None:
        """Always going down -> drawdown = (first - last) / first."""
        from atsm.evaluation.metrics import max_drawdown

        values = np.array([100.0, 80.0, 60.0, 40.0])
        expected = (100.0 - 40.0) / 100.0  # 0.6
        result = max_drawdown(values)
        assert abs(result - expected) < 1e-6

    def test_single_value(self) -> None:
        """Less than 2 values -> 0."""
        from atsm.evaluation.metrics import max_drawdown

        assert max_drawdown(np.array([100.0])) == 0.0

    def test_empty(self) -> None:
        """Empty -> 0."""
        from atsm.evaluation.metrics import max_drawdown

        assert max_drawdown(np.array([])) == 0.0


class TestTotalReturn:
    """Total return = (final - initial) / initial."""

    def test_known_return(self) -> None:
        """[100, 150] -> 50%."""
        from atsm.evaluation.metrics import total_return

        values = np.array([100.0, 150.0])
        assert abs(total_return(values) - 0.5) < 1e-6

    def test_loss(self) -> None:
        """[100, 80] -> -20%."""
        from atsm.evaluation.metrics import total_return

        values = np.array([100.0, 80.0])
        assert abs(total_return(values) - (-0.2)) < 1e-6

    def test_zero_initial(self) -> None:
        """Initial = 0 -> return 0."""
        from atsm.evaluation.metrics import total_return

        assert total_return(np.array([0.0, 100.0])) == 0.0


class TestWinRate:
    """Win rate = fraction of positive returns."""

    def test_known_winrate(self) -> None:
        """[0.1, -0.05, 0.03, -0.02] -> 2/4 = 0.5."""
        from atsm.evaluation.metrics import win_rate

        returns = np.array([0.1, -0.05, 0.03, -0.02])
        assert abs(win_rate(returns) - 0.5) < 1e-6

    def test_all_wins(self) -> None:
        """All positive -> 1.0."""
        from atsm.evaluation.metrics import win_rate

        assert win_rate(np.array([0.1, 0.2, 0.3])) == 1.0

    def test_empty(self) -> None:
        """Empty -> 0.0."""
        from atsm.evaluation.metrics import win_rate

        assert win_rate(np.array([])) == 0.0


class TestRobustnessGap:
    """Robustness gap = (normal - stress) / |normal|."""

    def test_known_gap(self) -> None:
        """Normal Sharpe 1.0, stress 0.7 -> gap = 0.3."""
        from atsm.evaluation.metrics import robustness_gap

        normal = np.array([1.0, 1.0, 1.0])
        stress = np.array([0.7, 0.7, 0.7])
        result = robustness_gap(normal, stress)
        assert abs(result - 0.3) < 1e-6

    def test_stress_better(self) -> None:
        """If stress is better, gap is negative."""
        from atsm.evaluation.metrics import robustness_gap

        normal = np.array([0.5])
        stress = np.array([0.8])
        assert robustness_gap(normal, stress) < 0.0


class TestCurriculumEntropy:
    """Shannon entropy of discretized config space."""

    def test_single_config(self) -> None:
        """One config -> entropy = 0."""
        from atsm.evaluation.metrics import curriculum_entropy

        configs = np.array([[0.5, 0.5, 0.5]])
        assert curriculum_entropy(configs) == 0.0

    def test_diverse_configs(self) -> None:
        """More diverse configs -> higher entropy."""
        from atsm.evaluation.metrics import curriculum_entropy

        rng = np.random.default_rng(42)
        uniform_configs = rng.uniform(0, 1, (100, 10))
        clustered_configs = np.tile(rng.uniform(0, 1, (1, 10)), (100, 1))
        clustered_configs += rng.normal(0, 0.01, clustered_configs.shape)

        uniform_entropy = curriculum_entropy(uniform_configs)
        clustered_entropy = curriculum_entropy(clustered_configs)
        assert uniform_entropy > clustered_entropy


class TestTeacherImprovementDelta:
    """Delta = mean(teacher) - mean(no_teacher)."""

    def test_positive_delta(self) -> None:
        """Teacher better -> positive delta."""
        from atsm.evaluation.metrics import teacher_improvement_delta

        teacher = np.array([1.0, 1.2, 0.8])
        no_teacher = np.array([0.5, 0.6, 0.4])
        result = teacher_improvement_delta(teacher, no_teacher)
        assert result > 0.0
        expected = np.mean(teacher) - np.mean(no_teacher)
        assert abs(result - expected) < 1e-6


class TestComputeEpisodeMetrics:
    """Integration: compute_episode_metrics wraps individual metrics."""

    def test_produces_valid_metrics(self) -> None:
        """All fields are populated correctly."""
        from atsm.evaluation.metrics import compute_episode_metrics

        values = np.array([1e6, 1.01e6, 1.03e6, 1.02e6, 1.05e6])
        returns = np.diff(values) / values[:-1]
        metrics = compute_episode_metrics(
            portfolio_values=values,
            step_returns=returns,
            num_trades=42,
        )

        assert isinstance(metrics, EpisodeMetrics)
        assert metrics.num_trades == 42
        assert metrics.final_portfolio_value == 1.05e6
        assert metrics.total_return > 0.0
        assert metrics.win is True
        assert metrics.max_drawdown >= 0.0


class TestComputeEvaluationSummary:
    """Aggregate metrics over multiple episodes."""

    def test_aggregation(self) -> None:
        """Mean/std computed over episodes."""
        from atsm.evaluation.metrics import compute_evaluation_summary

        episodes = [
            EpisodeMetrics(sharpe=1.0, sortino=1.5, max_drawdown=0.05,
                           total_return=0.10, win=True, num_trades=10,
                           final_portfolio_value=1.1e6),
            EpisodeMetrics(sharpe=0.5, sortino=0.8, max_drawdown=0.15,
                           total_return=-0.05, win=False, num_trades=20,
                           final_portfolio_value=0.95e6),
        ]

        summary = compute_evaluation_summary(episodes)
        assert "sharpe_mean" in summary
        assert "sharpe_std" in summary
        assert "win_rate" in summary
        assert abs(summary["sharpe_mean"] - 0.75) < 1e-6
        assert abs(summary["win_rate"] - 0.5) < 1e-6


# ===========================================================================
# Step 30: Baselines — Gate: All baselines run to completion
# ===========================================================================


class TestBaselines:
    """All 15 baselines produce valid portfolio weights."""

    @pytest.fixture
    def observation(self) -> NDArray[np.float64]:
        """Create a synthetic 769-dim observation."""
        from atsm.core.types import PER_ASSET_DIM, PER_ASSET_L2_BOOK, STUDENT_OBS_DIM

        rng = np.random.default_rng(42)
        obs = rng.standard_normal(STUDENT_OBS_DIM).astype(np.float64)
        # Set price histories to positive values
        for i in range(5):
            offset = i * PER_ASSET_DIM + PER_ASSET_L2_BOOK
            obs[offset:offset + 50] = 100.0 + rng.standard_normal(50) * 2.0
        return obs

    def test_all_baselines_exist(self) -> None:
        """get_all_baselines returns the 11 rule-based strategies."""
        from atsm.evaluation.baselines import get_all_baselines

        baselines = get_all_baselines()
        assert len(baselines) == 11

    def test_all_baselines_produce_valid_weights(
        self, observation: NDArray[np.float64]
    ) -> None:
        """Each baseline returns weights summing to ~1.0 with shape (6,)."""
        from atsm.evaluation.baselines import get_all_baselines

        baselines = get_all_baselines()
        for baseline in baselines:
            baseline.reset()
            weights = baseline.get_weights(observation)
            assert weights.shape == (6,), (
                f"{baseline.name}: shape {weights.shape} != (6,)"
            )
            assert abs(weights.sum() - 1.0) < 1e-4, (
                f"{baseline.name}: weights sum to {weights.sum()}"
            )
            assert np.all(weights >= -1e-6), (
                f"{baseline.name}: negative weights {weights}"
            )

    def test_buy_and_hold_drifts(self, observation: NDArray[np.float64]) -> None:
        """BuyAndHold starts equal and then follows prices."""
        from atsm.evaluation.baselines import BuyAndHold

        bh = BuyAndHold()
        bh.reset()
        np.testing.assert_allclose(bh.get_weights(observation), 1 / 6)

        moved = observation.copy()
        moved[PER_ASSET_L2_BOOK + 49] *= 2.0  # latest price of asset 0
        np.testing.assert_allclose(
            bh.get_weights(moved), np.array([2, 1, 1, 1, 1, 1]) / 7
        )

    def test_all_cash_is_all_cash(self, observation: NDArray[np.float64]) -> None:
        """AllCash puts everything in cash."""
        from atsm.evaluation.baselines import AllCash

        ac = AllCash()
        weights = ac.get_weights(observation)
        assert weights[-1] == 1.0
        assert np.sum(weights[:-1]) == 0.0

    def test_equal_weight_is_uniform(self, observation: NDArray[np.float64]) -> None:
        """EqualWeight distributes uniformly."""
        from atsm.evaluation.baselines import EqualWeight

        ew = EqualWeight()
        weights = ew.get_weights(observation)
        expected = 1.0 / 6.0
        np.testing.assert_array_almost_equal(weights, [expected] * 6)

    def test_baseline_names_unique(self) -> None:
        """All baselines have unique names."""
        from atsm.evaluation.baselines import get_all_baselines

        baselines = get_all_baselines()
        names = [b.name for b in baselines]
        assert len(names) == len(set(names)), f"Duplicate names: {names}"


# ===========================================================================
# Step 31: Stress Scenarios — Gate: All stress environments constructable
# ===========================================================================


class TestStressScenarios:
    """All 9 stress scenarios produce valid configs."""

    def test_all_scenarios_exist(self) -> None:
        """get_all_stress_scenarios returns 9 scenarios."""
        from atsm.evaluation.stress import get_all_stress_scenarios

        scenarios = get_all_stress_scenarios()
        assert len(scenarios) == 9

    def test_all_scenarios_have_valid_config(self) -> None:
        """Each scenario has a valid MarketConfig."""
        from atsm.evaluation.stress import get_all_stress_scenarios

        for scenario in get_all_stress_scenarios():
            cfg = scenario.market_config
            assert isinstance(cfg, MarketConfig), (
                f"{scenario.name}: not a MarketConfig"
            )
            assert cfg.num_assets == 5
            assert len(cfg.initial_prices) == 5
            assert len(cfg.volatilities) == 5
            assert cfg.correlation_matrix.shape == (5, 5)

    def test_all_scenarios_have_agent_configs(self) -> None:
        """Each scenario has at least one agent configured."""
        from atsm.evaluation.stress import get_all_stress_scenarios

        for scenario in get_all_stress_scenarios():
            total_agents = sum(ac.count for ac in scenario.agent_configs)
            assert total_agents >= 1, (
                f"{scenario.name}: no agents configured"
            )

    def test_scenario_names_unique(self) -> None:
        """All scenario names are unique."""
        from atsm.evaluation.stress import get_all_stress_scenarios

        names = [s.name for s in get_all_stress_scenarios()]
        assert len(names) == len(set(names))

    def test_get_by_name(self) -> None:
        """Can retrieve a specific scenario by name."""
        from atsm.evaluation.stress import get_all_stress_scenarios, get_stress_scenario

        scenarios = get_all_stress_scenarios()
        for scenario in scenarios:
            retrieved = get_stress_scenario(scenario.name)
            assert retrieved.name == scenario.name

    def test_get_unknown_raises(self) -> None:
        """Unknown name raises ValueError."""
        from atsm.evaluation.stress import get_stress_scenario

        with pytest.raises(ValueError):
            get_stress_scenario("nonexistent_scenario")

    def test_momentum_herding_has_many_momentum(self) -> None:
        """Momentum herding scenario has majority momentum traders."""
        from atsm.evaluation.stress import get_stress_scenario
        from atsm.core.types import AgentType

        scenario = get_stress_scenario("momentum_herding")
        momentum_count = sum(
            ac.count for ac in scenario.agent_configs
            if ac.agent_type == AgentType.MOMENTUM
        )
        total_count = sum(ac.count for ac in scenario.agent_configs)
        assert momentum_count / total_count >= 0.5

    def test_liquidity_withdrawal_minimal_market_makers(self) -> None:
        """Liquidity withdrawal has 1 MM with minimal aggressiveness."""
        from atsm.evaluation.stress import get_stress_scenario
        from atsm.core.types import AgentType

        scenario = get_stress_scenario("liquidity_withdrawal")
        mm_configs = [
            ac for ac in scenario.agent_configs
            if ac.agent_type == AgentType.MARKET_MAKER
        ]
        assert len(mm_configs) == 1
        assert mm_configs[0].count == 1
        assert mm_configs[0].aggressiveness <= 0.2

    def test_flash_crash_has_shocks(self) -> None:
        """Flash crash scenario has multiple shocks."""
        from atsm.evaluation.stress import get_stress_scenario

        scenario = get_stress_scenario("flash_crash")
        assert len(scenario.market_config.shocks) >= 2

    def test_high_fees_elevated(self) -> None:
        """High fees scenario has fee_rate >= 0.005."""
        from atsm.evaluation.stress import get_stress_scenario

        scenario = get_stress_scenario("high_fees")
        assert scenario.market_config.fee_rate >= 0.005

    def test_stress_configs_constructable(self) -> None:
        """All stress configs can be used to construct MultiAssetMarketEnv."""
        import atsm.agents.zoo  # noqa: F401 — triggers agent registration
        from atsm.evaluation.stress import get_all_stress_scenarios
        from atsm.envs.market_env import MultiAssetMarketEnv

        for scenario in get_all_stress_scenarios():
            env = MultiAssetMarketEnv(
                config=scenario.market_config,
                agent_configs=scenario.agent_configs,
                seed=42,
            )
            obs, info = env.reset()
            assert obs.shape == (769,), (
                f"{scenario.name}: obs shape {obs.shape}"
            )
            env.close()
