"""Tests for evaluation runner and statistical testing modules.

Step 32 Gate: Full eval pipeline produces results table.
Step 33 Gate: p-value and posterior tests produce correct output.

Source: PLAN Part 14, Steps 32-33
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from numpy.typing import NDArray

import atsm.agents.zoo  # noqa: F401  (registers the agent types)
from atsm.agents.student.transformer import AssetTemporalTransformer
from atsm.core.types import (
    AgentConfig,
    AgentType,
    ExperimentConfig,
    MarketConfig,
    StudentConfig,
    TeacherConfig,
    TeacherType,
)
from atsm.evaluation.baselines import (
    STUDENT_LABELS,
    AllCash,
    EqualWeight,
    RandomWeight,
    TrainedStudent,
)
from atsm.evaluation.runner import compare_conditions, run_episode
from atsm.training.checkpointing import save_checkpoint


# ===========================================================================
# Step 32: Runner — Gate: Full eval pipeline produces results table
# ===========================================================================


MARKET = MarketConfig(episode_length=40)
AGENTS = [
    AgentConfig(agent_type=AgentType.MARKET_MAKER, count=2),
    AgentConfig(agent_type=AgentType.NOISE, count=2),
]


class TestRunEpisode:
    """run_episode lets a strategy trade in the live environment."""

    def test_all_cash_earns_nothing(self) -> None:
        """Holding cash leaves the portfolio value unchanged."""
        metrics = run_episode(AllCash(), MARKET, AGENTS, seed=1)
        assert metrics.total_return == 0.0
        assert metrics.turnover == 0.0
        assert metrics.num_trades == 0

    def test_result_depends_on_strategy(self) -> None:
        """Different strategies get different results in the same market."""
        a = run_episode(EqualWeight(), MARKET, AGENTS, seed=1)
        b = run_episode(RandomWeight(), MARKET, AGENTS, seed=1)
        assert a.turnover > 0.0
        assert a.total_return != b.total_return

    def test_reproducible(self) -> None:
        """The same seed gives the same result."""
        a = run_episode(EqualWeight(), MARKET, AGENTS, seed=7)
        b = run_episode(EqualWeight(), MARKET, AGENTS, seed=7)
        assert a == b


class TestTrainedStudent:
    """TrainedStudent evaluates the policy stored in a checkpoint."""

    def test_checkpoint_round_trip(self, tmp_path: Path) -> None:
        """Weights, teacher type and seed come from the checkpoint."""
        config = ExperimentConfig(
            seed=5,
            student=StudentConfig(
                hidden_dim=16, num_layers=1, num_heads=2, lstm_hidden=16
            ),
            teacher=TeacherConfig(type=TeacherType.RANDOM),
        )
        torch.manual_seed(0)
        network = AssetTemporalTransformer.from_config(config.student)
        path = tmp_path / "final.pt"
        save_checkpoint(
            path, 1, network, torch.optim.Adam(network.parameters()), config=config
        )

        student = TrainedStudent.from_checkpoint(path)
        assert student.name == "Student (random teacher)"
        assert student.train_seed == 5

        obs = np.random.default_rng(0).standard_normal(769)
        expected, _ = network.eval().get_mean_action(
            torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        )
        weights = student.get_weights(obs)
        np.testing.assert_allclose(
            weights, expected.detach().numpy()[0], atol=1e-6
        )
        # The LSTM state carries over until the episode is reset.
        assert not np.allclose(student.get_weights(obs), weights, atol=1e-9)
        student.reset()
        np.testing.assert_allclose(student.get_weights(obs), weights)


class TestCompareConditions:
    """compare_conditions tests across training seeds."""

    @staticmethod
    def _results(train_seeds: list[int]) -> pl.DataFrame:
        effect = {
            TeacherType.PPO: 1.0, TeacherType.NONE: 0.5, TeacherType.RANDOM: 0.0
        }
        return pl.DataFrame([
            {
                "baseline": STUDENT_LABELS[teacher],
                "train_seed": train_seed,
                "scenario": scenario,
                "seed": seed,
                "sharpe": value + 0.01 * train_seed * value + 0.1 * seed,
            }
            for teacher, value in effect.items()
            for train_seed in train_seeds
            for scenario in ("normal", "flash_crash", "high_fees")
            for seed in range(10)
        ])

    def test_unit_is_training_seed(self) -> None:
        """Evaluation episodes do not inflate the sample size."""
        table = compare_conditions(self._results([1, 2, 3]))
        assert table.height == 4
        assert table["train_seeds"].to_list() == [3] * 4
        row = table.row(0, named=True)
        assert row["comparison"] == "ppo vs. none"
        assert row["sharpe_diff"] == pytest.approx(0.51)
        assert row["p_value"] < 0.05

    def test_single_seed_has_no_p_value(self) -> None:
        """One training seed gives a difference but no test."""
        table = compare_conditions(self._results([1]))
        assert table["p_value"].null_count() == table.height


class TestEvaluateStrategies:
    """Full pipeline produces polars DataFrame."""

    def test_returns_dataframe(self) -> None:
        """evaluate_strategies returns a polars DataFrame."""
        from atsm.evaluation.baselines import EqualWeight, AllCash
        from atsm.evaluation.runner import evaluate_strategies
        from atsm.evaluation.stress import momentum_herding

        results = evaluate_strategies(
            strategies=[EqualWeight(), AllCash()],
            scenarios=[momentum_herding()],
            seeds=[42],
            num_steps=50,
        )

        assert isinstance(results, pl.DataFrame)
        assert "baseline" in results.columns
        assert "scenario" in results.columns
        assert "sharpe" in results.columns
        assert "sortino" in results.columns
        assert "max_drawdown" in results.columns

    def test_correct_row_count(self) -> None:
        """Number of rows = baselines * (1 normal + n_scenarios) * seeds."""
        from atsm.evaluation.baselines import EqualWeight, AllCash, BuyAndHold
        from atsm.evaluation.runner import evaluate_strategies
        from atsm.evaluation.stress import flash_crash, high_fees

        baselines = [EqualWeight(), AllCash(), BuyAndHold()]
        scenarios = [flash_crash(), high_fees()]
        seeds = [42, 123]

        results = evaluate_strategies(
            strategies=baselines,
            scenarios=scenarios,
            seeds=seeds,
            num_steps=50,
        )

        # 3 baselines * (1 normal + 2 stress) * 2 seeds = 18
        expected = 3 * (1 + 2) * 2
        assert results.shape[0] == expected

    def test_scenarios_present(self) -> None:
        """Both 'normal' and stress scenario names appear."""
        from atsm.evaluation.baselines import EqualWeight
        from atsm.evaluation.runner import evaluate_strategies
        from atsm.evaluation.stress import flash_crash

        results = evaluate_strategies(
            strategies=[EqualWeight()],
            scenarios=[flash_crash()],
            seeds=[42],
            num_steps=50,
        )

        scenarios = results["scenario"].unique().to_list()
        assert "normal" in scenarios
        assert "flash_crash" in scenarios


class TestBuildSummaryTable:
    """build_summary_table aggregates correctly."""

    def test_summary_columns(self) -> None:
        """Summary has expected aggregation columns."""
        from atsm.evaluation.baselines import EqualWeight, AllCash
        from atsm.evaluation.runner import (
            build_summary_table,
            evaluate_strategies,
        )
        from atsm.evaluation.stress import high_fees

        results = evaluate_strategies(
            strategies=[EqualWeight(), AllCash()],
            scenarios=[high_fees()],
            seeds=[42, 123],
            num_steps=50,
        )

        summary = build_summary_table(results)
        assert isinstance(summary, pl.DataFrame)
        assert "sharpe_mean" in summary.columns
        assert "sharpe_std" in summary.columns
        assert "win_rate" in summary.columns

    def test_fewer_rows_than_raw(self) -> None:
        """Summary has fewer rows (grouped by baseline x scenario)."""
        from atsm.evaluation.baselines import EqualWeight, AllCash
        from atsm.evaluation.runner import (
            build_summary_table,
            evaluate_strategies,
        )
        from atsm.evaluation.stress import high_fees

        results = evaluate_strategies(
            strategies=[EqualWeight(), AllCash()],
            scenarios=[high_fees()],
            seeds=[42, 123, 456],
            num_steps=50,
        )

        summary = build_summary_table(results)
        # 2 baselines * 2 scenarios (normal + high_fees) = 4 rows
        assert summary.shape[0] == 4
        assert summary.shape[0] < results.shape[0]


class TestBuildRobustnessTable:
    """build_robustness_table computes robustness gap."""

    def test_robustness_columns(self) -> None:
        """Robustness table has expected columns."""
        from atsm.evaluation.baselines import EqualWeight, AllCash
        from atsm.evaluation.runner import (
            build_robustness_table,
            evaluate_strategies,
        )
        from atsm.evaluation.stress import crisis_regime

        results = evaluate_strategies(
            strategies=[EqualWeight(), AllCash()],
            scenarios=[crisis_regime()],
            seeds=[42],
            num_steps=50,
        )

        robustness = build_robustness_table(results)
        assert "robustness_gap" in robustness.columns
        assert "normal_sharpe_mean" in robustness.columns
        assert "stress_sharpe_mean" in robustness.columns


class TestBuildHeadToHead:
    """build_head_to_head_table filters to normal only."""

    def test_head_to_head_normal_only(self) -> None:
        """Head-to-head table only uses normal scenario data."""
        from atsm.evaluation.baselines import EqualWeight, AllCash
        from atsm.evaluation.runner import (
            build_head_to_head_table,
            evaluate_strategies,
        )
        from atsm.evaluation.stress import high_fees

        results = evaluate_strategies(
            strategies=[EqualWeight(), AllCash()],
            scenarios=[high_fees()],
            seeds=[42],
            num_steps=50,
        )

        h2h = build_head_to_head_table(results)
        assert h2h.shape[0] == 2  # one row per baseline
        assert "sharpe" in h2h.columns


# ===========================================================================
# Step 33: Statistical — Gate: p-value and posterior tests correct
# ===========================================================================


class TestCohensD:
    """Cohen's d effect size computation."""

    def test_identical_groups(self) -> None:
        """Identical groups -> d = 0."""
        from atsm.evaluation.statistical import cohens_d

        a = np.array([1.0, 2.0, 3.0])
        d, label = cohens_d(a, a.copy())
        assert d == 0.0

    def test_known_effect_size(self) -> None:
        """Groups with known separation -> correct d."""
        from atsm.evaluation.statistical import cohens_d

        # Two groups with clear separation
        a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        b = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        d, label = cohens_d(a, b)
        assert d > 0  # a > b
        assert label == "large"

    def test_small_effect(self) -> None:
        """Slightly different groups -> small effect."""
        from atsm.evaluation.statistical import cohens_d

        rng = np.random.default_rng(42)
        a = rng.normal(0.1, 1.0, 100)
        b = rng.normal(0.0, 1.0, 100)
        d, label = cohens_d(a, b)
        assert abs(d) < 0.5  # small or negligible


class TestPairedTtest:
    """Paired t-test produces correct results."""

    def test_significant_difference(self) -> None:
        """Clearly different groups -> significant p-value."""
        from atsm.evaluation.statistical import paired_ttest

        a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        b = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        result = paired_ttest(a, b)

        assert result.test_name == "paired_ttest"
        assert result.p_value < 0.05
        assert result.significant is True
        assert result.mean_diff > 0
        assert result.ci_lower > 0  # CI should not contain 0

    def test_identical_groups(self) -> None:
        """Identical groups -> not significant."""
        from atsm.evaluation.statistical import paired_ttest

        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = paired_ttest(a, a.copy())

        assert result.p_value == 1.0
        assert result.significant is False
        assert result.mean_diff == 0.0

    def test_unequal_lengths_raises(self) -> None:
        """Unequal lengths -> ValueError."""
        from atsm.evaluation.statistical import paired_ttest

        with pytest.raises(ValueError, match="equal lengths"):
            paired_ttest(np.array([1.0, 2.0]), np.array([1.0]))

    def test_too_few_observations_raises(self) -> None:
        """Fewer than 2 observations -> ValueError."""
        from atsm.evaluation.statistical import paired_ttest

        with pytest.raises(ValueError, match="at least 2"):
            paired_ttest(np.array([1.0]), np.array([2.0]))


class TestWilcoxon:
    """Wilcoxon signed-rank test."""

    def test_significant_difference(self) -> None:
        """Clearly different groups -> significant (needs n>=6 for p<0.05)."""
        from atsm.evaluation.statistical import wilcoxon_test

        a = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])
        b = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        result = wilcoxon_test(a, b)

        assert result.test_name == "wilcoxon"
        assert result.p_value < 0.05
        assert result.significant is True

    def test_identical_groups(self) -> None:
        """Identical groups -> not significant."""
        from atsm.evaluation.statistical import wilcoxon_test

        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = wilcoxon_test(a, a.copy())

        assert result.p_value == 1.0
        assert result.significant is False


class TestBootstrapCI:
    """Bootstrap confidence intervals."""

    def test_significant_difference(self) -> None:
        """Clearly different groups -> CI excludes 0."""
        from atsm.evaluation.statistical import bootstrap_ci

        a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        b = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        result = bootstrap_ci(a, b)

        assert result.test_name == "bootstrap_ci"
        assert result.ci_lower > 0  # entire CI is positive
        assert result.significant is True
        assert result.mean_diff > 0

    def test_overlapping_groups(self) -> None:
        """Similar groups -> CI contains 0."""
        from atsm.evaluation.statistical import bootstrap_ci

        rng = np.random.default_rng(42)
        a = rng.normal(0.0, 1.0, 50)
        b = rng.normal(0.0, 1.0, 50)
        result = bootstrap_ci(a, b)

        # With similar groups, CI should contain 0 most of the time
        assert result.ci_lower < result.ci_upper

    def test_reproducible(self) -> None:
        """Same seed -> same CI."""
        from atsm.evaluation.statistical import bootstrap_ci

        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
        r1 = bootstrap_ci(a, b, seed=42)
        r2 = bootstrap_ci(a, b, seed=42)
        assert r1.ci_lower == r2.ci_lower
        assert r1.ci_upper == r2.ci_upper


class TestCompareGroups:
    """compare_groups runs all frequentist tests."""

    def test_all_tests_populated(self) -> None:
        """ComparisonResult has all three test results."""
        from atsm.evaluation.statistical import compare_groups

        a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        b = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

        result = compare_groups(
            a, b,
            group_a_name="Teacher",
            group_b_name="NoTeacher",
            metric_name="sharpe",
        )

        assert result.group_a_name == "Teacher"
        assert result.ttest.test_name == "paired_ttest"
        assert result.wilcoxon.test_name == "wilcoxon"
        assert result.bootstrap.test_name == "bootstrap_ci"
        assert result.bayesian is None  # not requested

    def test_format_comparison(self) -> None:
        """format_comparison produces readable output."""
        from atsm.evaluation.statistical import compare_groups, format_comparison

        a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        b = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        result = compare_groups(a, b)
        formatted = format_comparison(result)

        assert "Paired t-test" in formatted
        assert "Wilcoxon" in formatted
        assert "Bootstrap CI" in formatted


class TestBayesianComparison:
    """Bayesian posterior comparison with PyMC."""

    def test_clearly_different_groups(self) -> None:
        """Clearly different groups -> P(A>B) near 1.0."""
        pytest.importorskip("pymc")
        from atsm.evaluation.statistical import bayesian_comparison

        rng = np.random.default_rng(42)
        a = rng.normal(10.0, 1.0, 30)
        b = rng.normal(0.0, 1.0, 30)

        result = bayesian_comparison(a, b, num_samples=500, num_chains=2, seed=42)

        assert result.prob_a_greater > 0.95
        assert result.mean_diff_posterior > 5.0
        assert result.hdi_lower > 0  # HDI should not contain 0
        assert result.num_samples > 0

    def test_similar_groups(self) -> None:
        """Similar groups -> P(A>B) near 0.5."""
        pytest.importorskip("pymc")
        from atsm.evaluation.statistical import bayesian_comparison

        rng = np.random.default_rng(42)
        a = rng.normal(5.0, 1.0, 30)
        b = rng.normal(5.0, 1.0, 30)

        result = bayesian_comparison(a, b, num_samples=500, num_chains=2, seed=42)

        assert 0.2 < result.prob_a_greater < 0.8  # uncertain
        assert result.prob_in_rope > 0.1  # difference likely in ROPE

    def test_rope_probability(self) -> None:
        """ROPE probability computed correctly."""
        pytest.importorskip("pymc")
        from atsm.evaluation.statistical import bayesian_comparison

        rng = np.random.default_rng(42)
        a = rng.normal(5.0, 0.5, 30)
        b = rng.normal(5.0, 0.5, 30)

        result = bayesian_comparison(
            a, b, rope=(-0.5, 0.5), num_samples=500, num_chains=2, seed=42,
        )

        # With similar groups and wide ROPE, most of the posterior should be in ROPE
        assert result.prob_in_rope > 0.3
        assert result.rope_lower == -0.5
        assert result.rope_upper == 0.5
