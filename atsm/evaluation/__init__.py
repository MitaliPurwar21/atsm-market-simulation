"""Evaluation framework: metrics, baselines, stress scenarios, statistical tests."""

from atsm.evaluation.metrics import (
    annualized_sharpe,
    annualized_sortino,
    compute_episode_metrics,
    compute_evaluation_summary,
    curriculum_entropy,
    max_drawdown,
    robustness_gap,
    teacher_improvement_delta,
    total_return,
    win_rate,
)

__all__ = [
    "annualized_sharpe",
    "annualized_sortino",
    "compute_episode_metrics",
    "compute_evaluation_summary",
    "curriculum_entropy",
    "max_drawdown",
    "robustness_gap",
    "teacher_improvement_delta",
    "total_return",
    "win_rate",
]
