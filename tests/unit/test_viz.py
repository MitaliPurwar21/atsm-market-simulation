"""Tests for visualization module: all 8 figures render correctly.

Step 34 Gate: All figures render without error and produce valid Figure objects.

Source: PLAN Part 14, Step 34
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest
from matplotlib.figure import Figure

# Use non-interactive backend for testing
matplotlib.use("Agg")


class TestPlotLearningCurves:
    """Figure 1: Learning curves."""

    def test_renders_figure(self) -> None:
        """Returns a matplotlib Figure."""
        from atsm.viz.figures import plot_learning_curves

        histories = {
            "With Teacher": list(np.linspace(0.0, 1.2, 200) + np.random.randn(200) * 0.1),
            "Without Teacher": list(np.linspace(0.0, 0.7, 200) + np.random.randn(200) * 0.1),
            "Random Teacher": list(np.linspace(0.0, 0.9, 200) + np.random.randn(200) * 0.1),
        }
        fig = plot_learning_curves(histories)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_short_history(self) -> None:
        """Handles histories shorter than window size."""
        from atsm.viz.figures import plot_learning_curves

        fig = plot_learning_curves({"Short": [0.1, 0.2, 0.3]}, window=50)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotHeadToHead:
    """Figure 2: Head-to-head baseline comparison."""

    def test_renders_figure(self) -> None:
        """Returns a matplotlib Figure with grouped bars."""
        from atsm.viz.figures import plot_head_to_head

        baselines = ["BuyAndHold", "EqualWeight", "RiskParity", "Teacher"]
        metrics = {
            "Sharpe": [0.5, 0.6, 0.8, 1.2],
            "Sortino": [0.7, 0.9, 1.1, 1.8],
            "Win Rate": [0.45, 0.52, 0.58, 0.72],
        }
        fig = plot_head_to_head(baselines, metrics)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotRobustnessGap:
    """Figure 3: Robustness gap horizontal bar chart."""

    def test_renders_figure(self) -> None:
        """Returns a Figure with colored bars."""
        from atsm.viz.figures import plot_robustness_gap

        baselines = ["Teacher", "NoTeacher", "Random", "BuyAndHold", "EqualWeight"]
        gaps = [0.12, 0.35, 0.28, 0.45, 0.22]
        fig = plot_robustness_gap(baselines, gaps)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotCurriculumTrajectory:
    """Figure 4: Curriculum trajectory (PCA)."""

    def test_renders_figure(self) -> None:
        """Returns a Figure with scatter plot."""
        from atsm.viz.figures import plot_curriculum_trajectory

        rng = np.random.default_rng(42)
        # Simulate configs that drift over training
        configs = np.cumsum(rng.standard_normal((500, 10)), axis=0) * 0.1
        fig = plot_curriculum_trajectory(configs)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_small_configs(self) -> None:
        """Handles small number of configs (>= 2)."""
        from atsm.viz.figures import plot_curriculum_trajectory

        configs = np.random.randn(5, 10)
        fig = plot_curriculum_trajectory(configs)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_single_config_raises(self) -> None:
        """Single config raises ValueError."""
        from atsm.viz.figures import plot_curriculum_trajectory

        with pytest.raises(ValueError, match="at least 2"):
            plot_curriculum_trajectory(np.random.randn(1, 10))

    def test_1d_config_raises(self) -> None:
        """1D config raises ValueError."""
        from atsm.viz.figures import plot_curriculum_trajectory

        with pytest.raises(ValueError, match="config_dim must be >= 2"):
            plot_curriculum_trajectory(np.random.randn(5, 1))


class TestPlotRadarChart:
    """Figure 5: Radar chart."""

    def test_renders_figure(self) -> None:
        """Returns a polar Figure."""
        from atsm.viz.figures import plot_radar_chart

        baselines = ["Teacher", "NoTeacher", "BuyAndHold"]
        metrics = {
            "Sharpe": [1.2, 0.7, 0.5],
            "Sortino": [1.8, 0.9, 0.7],
            "Win Rate": [0.72, 0.52, 0.45],
            "1 - MaxDD": [0.92, 0.85, 0.80],
            "1 - Robustness Gap": [0.88, 0.65, 0.55],
        }
        fig = plot_radar_chart(baselines, metrics)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotDrawdownComparison:
    """Figure 6: Drawdown comparison."""

    def test_renders_figure(self) -> None:
        """Returns a Figure with drawdown time series."""
        from atsm.viz.figures import plot_drawdown_comparison

        rng = np.random.default_rng(42)
        curves = {
            "Teacher": np.clip(np.cumsum(rng.standard_normal(1000) * 0.001), 0, 0.3),
            "NoTeacher": np.clip(np.cumsum(rng.standard_normal(1000) * 0.002), 0, 0.5),
        }
        fig = plot_drawdown_comparison(curves)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotStressHeatmap:
    """Figure 7: Stress scenario heatmap."""

    def test_renders_figure(self) -> None:
        """Returns a Figure with annotated heatmap."""
        from atsm.viz.figures import plot_stress_heatmap

        baselines = ["Teacher", "NoTeacher", "EqualWeight", "BuyAndHold"]
        scenarios = ["normal", "herding", "liquidity", "crash", "crisis"]
        rng = np.random.default_rng(42)
        matrix = rng.uniform(-0.5, 1.5, (4, 5))

        fig = plot_stress_heatmap(baselines, scenarios, matrix)
        assert isinstance(fig, Figure)
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotTeacherImprovementDelta:
    """Figure 8: Teacher improvement delta."""

    def test_renders_figure(self) -> None:
        """Returns a 2-panel Figure."""
        from atsm.viz.figures import plot_teacher_improvement_delta

        checkpoints = list(range(0, 5000, 500))
        teacher = [0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.05, 1.1, 1.15, 1.2]
        no_teacher = [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.58, 0.6, 0.62]

        fig = plot_teacher_improvement_delta(checkpoints, teacher, no_teacher)
        assert isinstance(fig, Figure)
        # Should have 2 subplots
        assert len(fig.axes) == 2
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestSaveFigure:
    """save_figure utility."""

    def test_save_to_png(self, tmp_path: Any) -> None:
        """Saves a figure to PNG file."""
        from atsm.viz.figures import plot_learning_curves, save_figure

        fig = plot_learning_curves({"Test": [0.1, 0.2, 0.3, 0.4, 0.5]})
        path = str(tmp_path / "test_fig.png")
        save_figure(fig, path)

        import os
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0


# Need this import for tmp_path fixture
from typing import Any
