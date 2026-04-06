"""Publication-quality figures for the ATSM research paper.

All 8 figures needed for the paper and presentation:
    1. Learning curves (Sharpe over training iterations)
    2. Head-to-head baseline comparison (grouped bar chart)
    3. Robustness gap comparison (horizontal bar chart)
    4. Curriculum trajectory (t-SNE/PCA of teacher configs over time)
    5. Radar chart (multi-metric comparison across baselines)
    6. Drawdown comparison (time-series overlay)
    7. Stress scenario heatmap (baselines x scenarios matrix)
    8. Teacher improvement delta (line chart over training)

All figures use matplotlib + seaborn for publication quality.
Style changes are scoped via plt.rc_context() to avoid polluting
the caller's global rcParams.

CLAUDE.md: "For any visualization that will go in the paper, use matplotlib + seaborn."

Source: PLAN Part 14, Step 34
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Publication defaults — applied via rc_context, never globally
PAPER_STYLE: dict[str, Any] = {
    "figure.figsize": (8, 5),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 2.0,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
}

# Set seaborn palette once at module level (intentionally global)
sns.set_palette("colorblind")


# ---------------------------------------------------------------------------
# Figure 1: Learning Curves
# ---------------------------------------------------------------------------


def plot_learning_curves(
    sharpe_histories: dict[str, list[float]],
    window: int = 50,
    title: str = "Student Sharpe Ratio During Training",
) -> Figure:
    """Plot smoothed learning curves for multiple training regimes.

    Shows Sharpe ratio over outer iterations with rolling-mean smoothing.
    Used to compare teacher-trained vs no-teacher vs random-teacher.

    Args:
        sharpe_histories: Dict mapping regime name to list of per-iteration Sharpe.
        window: Rolling window size for smoothing.
        title: Figure title.

    Returns:
        matplotlib Figure.
    """
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots()

        for name, sharpes in sharpe_histories.items():
            arr = np.array(sharpes)
            # Rolling mean
            if len(arr) >= window:
                kernel = np.ones(window) / window
                smoothed = np.convolve(arr, kernel, mode="valid")
                x = np.arange(window - 1, len(arr))
            else:
                smoothed = arr
                x = np.arange(len(arr))

            line, = ax.plot(x, smoothed, label=name)
            # Light raw data in background — pin to same color
            ax.plot(np.arange(len(arr)), arr, alpha=0.15, color=line.get_color())

        ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Target (1.0)")
        ax.set_xlabel("Outer Iteration")
        ax.set_ylabel("Sharpe Ratio")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Head-to-Head Baseline Comparison
# ---------------------------------------------------------------------------


def plot_head_to_head(
    baseline_names: list[str],
    metrics: dict[str, list[float]],
    title: str = "Baseline Comparison (Normal Conditions)",
) -> Figure:
    """Grouped bar chart comparing baselines across metrics.

    Args:
        baseline_names: List of baseline names.
        metrics: Dict mapping metric name to list of values (same order as baselines).
        title: Figure title.

    Returns:
        matplotlib Figure.
    """
    with plt.rc_context(PAPER_STYLE):
        n_baselines = len(baseline_names)
        n_metrics = len(metrics)
        x = np.arange(n_baselines)
        width = 0.8 / n_metrics

        fig, ax = plt.subplots(figsize=(max(10, n_baselines * 1.2), 6))

        for i, (metric_name, values) in enumerate(metrics.items()):
            offset = (i - n_metrics / 2 + 0.5) * width
            ax.bar(x + offset, values, width, label=metric_name)

        ax.set_xlabel("Baseline Strategy")
        ax.set_ylabel("Metric Value")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(baseline_names, rotation=45, ha="right")
        ax.legend()
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Robustness Gap
# ---------------------------------------------------------------------------


def plot_robustness_gap(
    baseline_names: list[str],
    gaps: list[float],
    title: str = "Robustness Gap (Normal vs Stress)",
) -> Figure:
    """Horizontal bar chart of robustness gap per baseline.

    Lower gap = more robust. Bars are colored by magnitude.

    Args:
        baseline_names: List of baseline names.
        gaps: List of robustness gap values (same order).
        title: Figure title.

    Returns:
        matplotlib Figure.
    """
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(8, max(4, len(baseline_names) * 0.5)))

        gaps_arr = np.array(gaps)
        colors = ["#2ecc71" if g < 0.2 else "#e74c3c" for g in gaps_arr]

        sorted_idx = np.argsort(gaps_arr)
        sorted_names = [baseline_names[i] for i in sorted_idx]
        sorted_gaps = gaps_arr[sorted_idx]
        sorted_colors = [colors[i] for i in sorted_idx]

        ax.barh(sorted_names, sorted_gaps, color=sorted_colors)
        ax.axvline(x=0.2, color="red", linestyle="--", alpha=0.7, label="20% threshold")
        ax.set_xlabel("Robustness Gap")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Curriculum Trajectory (PCA)
# ---------------------------------------------------------------------------


def plot_curriculum_trajectory(
    config_vectors: NDArray[np.float64],
    title: str = "Teacher Curriculum Trajectory (PCA)",
) -> Figure:
    """2D PCA projection of teacher config vectors over training.

    Points are colored by training iteration (early=blue, late=red).
    Shows how the teacher's strategy evolves from exploration to
    focused adversarial configurations.

    Args:
        config_vectors: Array of shape (num_iterations, config_dim).
            Requires at least 2 iterations and config_dim >= 2.
        title: Figure title.

    Returns:
        matplotlib Figure.

    Raises:
        ValueError: If fewer than 2 configs or config_dim < 2.
    """
    if config_vectors.shape[0] < 2:
        raise ValueError("plot_curriculum_trajectory requires at least 2 config vectors.")
    if config_vectors.ndim < 2 or config_vectors.shape[1] < 2:
        raise ValueError("config_dim must be >= 2 for PCA projection.")

    with plt.rc_context(PAPER_STYLE):
        # PCA projection to 2D
        centered = config_vectors - config_vectors.mean(axis=0)
        cov = np.cov(centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        # Take top 2 components (largest eigenvalues are last)
        top2 = eigenvectors[:, -2:][:, ::-1]
        projected = centered @ top2

        fig, ax = plt.subplots()
        n = len(config_vectors)
        colors = np.linspace(0, 1, n)

        scatter = ax.scatter(
            projected[:, 0],
            projected[:, 1],
            c=colors,
            cmap="coolwarm",
            s=10,
            alpha=0.7,
        )

        # Connect consecutive points with thin lines
        ax.plot(projected[:, 0], projected[:, 1], alpha=0.1, color="gray", linewidth=0.5)

        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Training Progress (normalized)")
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(title)
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Radar Chart
# ---------------------------------------------------------------------------


def plot_radar_chart(
    baseline_names: list[str],
    metrics: dict[str, list[float]],
    title: str = "Multi-Metric Baseline Comparison",
) -> Figure:
    """Radar (spider) chart comparing baselines across multiple metrics.

    Each axis represents one metric, each baseline is a polygon.
    Callers should normalize metrics to comparable scales (e.g., [0, 1])
    before passing them, otherwise axes with larger ranges will dominate.

    Args:
        baseline_names: List of baseline names to compare.
        metrics: Dict mapping metric name to list of values per baseline.
        title: Figure title.

    Returns:
        matplotlib Figure.
    """
    with plt.rc_context(PAPER_STYLE):
        metric_names = list(metrics.keys())
        n_metrics = len(metric_names)
        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles.append(angles[0])  # close the polygon

        fig, ax = plt.subplots(subplot_kw={"polar": True}, figsize=(8, 8))
        colors = sns.color_palette("colorblind", len(baseline_names))

        for i, name in enumerate(baseline_names):
            values = [metrics[m][i] for m in metric_names]
            values.append(values[0])  # close polygon
            ax.plot(angles, values, "o-", label=name, color=colors[i], linewidth=2)
            ax.fill(angles, values, alpha=0.1, color=colors[i])

        ax.set_thetagrids(
            np.degrees(angles[:-1]),
            metric_names,
        )
        ax.set_title(title, y=1.08)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 6: Drawdown Comparison
# ---------------------------------------------------------------------------


def plot_drawdown_comparison(
    drawdown_curves: dict[str, NDArray[np.float64]],
    title: str = "Drawdown Over Episode",
) -> Figure:
    """Time-series overlay of drawdown curves for multiple strategies.

    Shows how each strategy's drawdown evolves within a single episode.

    Args:
        drawdown_curves: Dict mapping strategy name to drawdown array.
            Each array contains the running drawdown at each timestep
            as a positive fraction [0, 1].
        title: Figure title.

    Returns:
        matplotlib Figure.
    """
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots()

        for name, dd in drawdown_curves.items():
            ax.plot(np.arange(len(dd)), -dd * 100, label=name)

        ax.axhline(y=-15, color="red", linestyle="--", alpha=0.5, label="15% threshold")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Drawdown (%)")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 7: Stress Scenario Heatmap
# ---------------------------------------------------------------------------


def plot_stress_heatmap(
    baseline_names: list[str],
    scenario_names: list[str],
    sharpe_matrix: NDArray[np.float64],
    title: str = "Sharpe Ratio: Baselines x Stress Scenarios",
) -> Figure:
    """Heatmap of Sharpe ratios across baselines and stress scenarios.

    Rows are baselines, columns are scenarios. Color intensity shows
    performance. Used for the paper's main results table visualization.

    Args:
        baseline_names: List of baseline names (rows).
        scenario_names: List of scenario names (columns).
        sharpe_matrix: 2D array of shape (n_baselines, n_scenarios).
        title: Figure title.

    Returns:
        matplotlib Figure.
    """
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(
            figsize=(max(8, len(scenario_names) * 1.5), max(5, len(baseline_names) * 0.6))
        )

        sns.heatmap(
            sharpe_matrix,
            annot=True,
            fmt=".2f",
            xticklabels=scenario_names,
            yticklabels=baseline_names,
            cmap="RdYlGn",
            center=0,
            ax=ax,
            linewidths=0.5,
        )

        ax.set_title(title)
        ax.set_xlabel("Stress Scenario")
        ax.set_ylabel("Baseline")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 8: Teacher Improvement Delta
# ---------------------------------------------------------------------------


def plot_teacher_improvement_delta(
    checkpoints: list[int],
    teacher_sharpes: list[float],
    no_teacher_sharpes: list[float],
    title: str = "Teacher Improvement Delta Over Training",
) -> Figure:
    """Line chart showing the growing gap between teacher and no-teacher.

    At each training checkpoint, plots the Sharpe of the teacher-trained
    student vs the no-teacher student. The widening gap demonstrates
    the teacher's value.

    Args:
        checkpoints: Training iteration checkpoints.
        teacher_sharpes: Sharpe at each checkpoint (with teacher).
        no_teacher_sharpes: Sharpe at each checkpoint (without teacher).
        title: Figure title.

    Returns:
        matplotlib Figure.
    """
    with plt.rc_context(PAPER_STYLE):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

        # Top: both learning curves
        ax1.plot(checkpoints, teacher_sharpes, "o-", label="With Teacher", color="#2ecc71")
        ax1.plot(checkpoints, no_teacher_sharpes, "s-", label="Without Teacher", color="#e74c3c")
        ax1.fill_between(
            checkpoints,
            no_teacher_sharpes,
            teacher_sharpes,
            alpha=0.2,
            color="#2ecc71",
        )
        ax1.set_ylabel("Sharpe Ratio")
        ax1.set_title(title)
        ax1.legend()

        # Bottom: delta
        deltas = [t - n for t, n in zip(teacher_sharpes, no_teacher_sharpes)]
        ax2.plot(checkpoints, deltas, "D-", color="#3498db", label="Delta (Teacher - NoTeacher)")
        ax2.fill_between(checkpoints, 0, deltas, alpha=0.2, color="#3498db")
        ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax2.set_xlabel("Training Iteration")
        ax2.set_ylabel("Sharpe Delta")
        ax2.legend()

        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Utility: save all figures
# ---------------------------------------------------------------------------


def save_figure(
    fig: Figure,
    path: str,
    dpi: int = 300,
) -> None:
    """Save a figure to disk at publication resolution.

    Args:
        fig: matplotlib Figure to save.
        path: Output file path (e.g., 'figures/fig1_learning_curves.pdf').
        dpi: Resolution for raster formats (PNG). PDF/SVG ignore this.
    """
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.1)
    logger.info("Saved figure to %s", path)
    plt.close(fig)
