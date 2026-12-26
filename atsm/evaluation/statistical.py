"""Statistical testing for evaluation: frequentist + Bayesian.

Provides rigorous statistical comparison between baselines:

Frequentist:
    - Paired t-test (parametric, assumes normality)
    - Wilcoxon signed-rank test (non-parametric)
    - Bootstrap confidence intervals
    - Cohen's d effect size

Bayesian (PyMC):
    - Posterior comparison of two groups
    - P(group_a > group_b) from posterior samples
    - HDI (Highest Density Interval) for the difference

Source: PLAN Part 9, lines 818-820; Part 14, Step 33
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats as scipy_stats

from atsm.core.constants import (
    BOOTSTRAP_RESAMPLES,
    COHENS_D_LARGE,
    SIGNIFICANCE_LEVEL,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FrequentistResult:
    """Result of a frequentist statistical test.

    Attributes:
        test_name: Name of the statistical test performed.
        statistic: Test statistic value.
        p_value: Two-sided p-value.
        significant: Whether the result is significant at SIGNIFICANCE_LEVEL.
        effect_size: Cohen's d effect size (if applicable).
        effect_size_label: 'small', 'medium', or 'large'.
        ci_lower: Lower bound of 95% confidence interval for the difference.
        ci_upper: Upper bound of 95% confidence interval for the difference.
        mean_diff: Mean difference (group_a - group_b).
    """

    test_name: str = ""
    statistic: float = 0.0
    p_value: float = 1.0
    significant: bool = False
    effect_size: float = 0.0
    effect_size_label: str = ""
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    mean_diff: float = 0.0


@dataclass
class BayesianResult:
    """Result of a Bayesian posterior comparison.

    Attributes:
        prob_a_greater: P(mu_a > mu_b) from posterior samples.
        mean_diff_posterior: Mean of the posterior difference (mu_a - mu_b).
        hdi_lower: Lower bound of 94% HDI for the difference.
        hdi_upper: Upper bound of 94% HDI for the difference.
        num_samples: Number of posterior samples drawn.
        rope_lower: Lower bound of Region of Practical Equivalence.
        rope_upper: Upper bound of Region of Practical Equivalence.
        prob_in_rope: Probability that the difference falls within ROPE.
    """

    prob_a_greater: float = 0.5
    mean_diff_posterior: float = 0.0
    hdi_lower: float = 0.0
    hdi_upper: float = 0.0
    num_samples: int = 0
    rope_lower: float = -0.1
    rope_upper: float = 0.1
    prob_in_rope: float = 0.0


@dataclass
class ComparisonResult:
    """Combined frequentist + Bayesian comparison between two groups.

    Attributes:
        group_a_name: Name of the first group (e.g., 'TeacherStudent').
        group_b_name: Name of the second group (e.g., 'NoTeacher').
        metric_name: Metric being compared (e.g., 'sharpe').
        ttest: Paired t-test result.
        wilcoxon: Wilcoxon signed-rank test result.
        bootstrap: Bootstrap confidence interval result.
        bayesian: Bayesian posterior comparison (None if PyMC unavailable).
    """

    group_a_name: str = ""
    group_b_name: str = ""
    metric_name: str = ""
    ttest: FrequentistResult = field(default_factory=FrequentistResult)
    wilcoxon: FrequentistResult = field(default_factory=FrequentistResult)
    bootstrap: FrequentistResult = field(default_factory=FrequentistResult)
    bayesian: BayesianResult | None = None


# ---------------------------------------------------------------------------
# Frequentist tests
# ---------------------------------------------------------------------------


def cohens_d(group_a: NDArray, group_b: NDArray) -> tuple[float, str]:
    """Compute Cohen's d effect size for two independent groups.

    Uses the pooled standard deviation formula. For paired data,
    use paired_cohens_d instead.

    Args:
        group_a: Metric values for group A.
        group_b: Metric values for group B.

    Returns:
        Tuple of (d_value, label) where label is 'small', 'medium', or 'large'.
    """
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return 0.0, "insufficient_data"

    var_a = float(np.var(group_a, ddof=1))
    var_b = float(np.var(group_b, ddof=1))

    # Pooled standard deviation
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled_std < 1e-12:
        return 0.0, "zero_variance"

    d = float((np.mean(group_a) - np.mean(group_b)) / pooled_std)
    return _label_effect_size(d)


def paired_cohens_d(group_a: NDArray, group_b: NDArray) -> tuple[float, str]:
    """Compute Cohen's d_z effect size for paired data.

    Uses std of the differences as the denominator, which accounts for
    within-pair correlation and is the correct formula for paired designs
    (e.g., same seeds across two training regimes).

    Args:
        group_a: Metric values for group A.
        group_b: Metric values for group B (same length, paired).

    Returns:
        Tuple of (d_z_value, label).
    """
    if len(group_a) < 2 or len(group_a) != len(group_b):
        return 0.0, "insufficient_data"

    diff = group_a - group_b
    std_diff = float(np.std(diff, ddof=1))
    if std_diff < 1e-12:
        return 0.0, "zero_variance"

    d_z = float(np.mean(diff) / std_diff)
    return _label_effect_size(d_z)


def _label_effect_size(d: float) -> tuple[float, str]:
    """Label a Cohen's d value by magnitude.

    Args:
        d: Cohen's d value.

    Returns:
        Tuple of (d, label) where label is 'negligible', 'small', 'medium', or 'large'.
    """
    abs_d = abs(d)
    if abs_d >= COHENS_D_LARGE:
        label = "large"
    elif abs_d >= 0.5:
        label = "medium"
    elif abs_d >= 0.2:
        label = "small"
    else:
        label = "negligible"
    return d, label


def paired_ttest(
    group_a: NDArray,
    group_b: NDArray,
    alpha: float = SIGNIFICANCE_LEVEL,
) -> FrequentistResult:
    """Perform a paired two-sided t-test.

    Requires equal-length arrays (paired observations, e.g., same seeds).

    Args:
        group_a: Metric values for group A.
        group_b: Metric values for group B.
        alpha: Significance level.

    Returns:
        FrequentistResult with test statistic and p-value.

    Raises:
        ValueError: If arrays have different lengths or fewer than 2 elements.
    """
    if len(group_a) != len(group_b):
        raise ValueError(
            f"Paired t-test requires equal lengths: {len(group_a)} != {len(group_b)}"
        )
    if len(group_a) < 2:
        raise ValueError("Paired t-test requires at least 2 observations")

    diff = group_a - group_b
    mean_diff = float(np.mean(diff))

    # Handle identical groups (zero variance in differences)
    if np.all(diff == 0):
        return FrequentistResult(
            test_name="paired_ttest",
            statistic=0.0,
            p_value=1.0,
            significant=False,
            mean_diff=0.0,
        )

    stat, p_val = scipy_stats.ttest_rel(group_a, group_b)
    d, d_label = paired_cohens_d(group_a, group_b)
    se = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
    t_crit = float(scipy_stats.t.ppf(1 - alpha / 2, df=len(diff) - 1))

    return FrequentistResult(
        test_name="paired_ttest",
        statistic=float(stat),
        p_value=float(p_val),
        significant=float(p_val) < alpha,
        effect_size=d,
        effect_size_label=d_label,
        ci_lower=mean_diff - t_crit * se,
        ci_upper=mean_diff + t_crit * se,
        mean_diff=mean_diff,
    )


def wilcoxon_test(
    group_a: NDArray,
    group_b: NDArray,
    alpha: float = SIGNIFICANCE_LEVEL,
) -> FrequentistResult:
    """Perform a Wilcoxon signed-rank test (non-parametric paired test).

    Args:
        group_a: Metric values for group A.
        group_b: Metric values for group B.
        alpha: Significance level.

    Returns:
        FrequentistResult with test statistic and p-value.

    Raises:
        ValueError: If arrays have different lengths or fewer than 2 elements.
    """
    if len(group_a) != len(group_b):
        raise ValueError(
            f"Wilcoxon test requires equal lengths: {len(group_a)} != {len(group_b)}"
        )
    if len(group_a) < 2:
        raise ValueError("Wilcoxon test requires at least 2 observations")

    diff = group_a - group_b

    # Wilcoxon cannot handle all-zero differences
    if np.all(diff == 0):
        return FrequentistResult(
            test_name="wilcoxon",
            statistic=0.0,
            p_value=1.0,
            significant=False,
            mean_diff=0.0,
        )

    stat, p_val = scipy_stats.wilcoxon(group_a, group_b)
    d, d_label = paired_cohens_d(group_a, group_b)

    return FrequentistResult(
        test_name="wilcoxon",
        statistic=float(stat),
        p_value=float(p_val),
        significant=float(p_val) < alpha,
        effect_size=d,
        effect_size_label=d_label,
        mean_diff=float(np.mean(diff)),
    )


def bootstrap_ci(
    group_a: NDArray,
    group_b: NDArray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = SIGNIFICANCE_LEVEL,
    seed: int = 42,
) -> FrequentistResult:
    """Compute bootstrap confidence interval for mean difference.

    Uses the percentile method with paired resampling.

    Args:
        group_a: Metric values for group A.
        group_b: Metric values for group B.
        n_resamples: Number of bootstrap resamples.
        alpha: Significance level (CI = 1 - alpha).
        seed: Random seed for reproducibility.

    Returns:
        FrequentistResult with bootstrap CI bounds.
    """
    rng = np.random.default_rng(seed)
    n = min(len(group_a), len(group_b))

    if n < 2:
        return FrequentistResult(
            test_name="bootstrap_ci",
            mean_diff=float(np.mean(group_a[:n]) - np.mean(group_b[:n])) if n > 0 else 0.0,
        )

    diffs = np.zeros(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(np.mean(group_a[idx]) - np.mean(group_b[idx]))

    ci_lower = float(np.percentile(diffs, 100 * alpha / 2))
    ci_upper = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    mean_diff = float(np.mean(group_a[:n]) - np.mean(group_b[:n]))

    # Two-sided: significant if CI doesn't contain 0
    significant = ci_lower > 0 or ci_upper < 0

    d, d_label = paired_cohens_d(group_a[:n], group_b[:n])

    return FrequentistResult(
        test_name="bootstrap_ci",
        statistic=mean_diff,
        p_value=float("nan"),  # bootstrap CI does not produce a p-value
        significant=significant,
        effect_size=d,
        effect_size_label=d_label,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        mean_diff=mean_diff,
    )


# ---------------------------------------------------------------------------
# Bayesian comparison (PyMC)
# ---------------------------------------------------------------------------


def bayesian_comparison(
    group_a: NDArray,
    group_b: NDArray,
    rope: tuple[float, float] = (-0.1, 0.1),
    num_samples: int = 2000,
    num_chains: int = 2,
    seed: int = 42,
) -> BayesianResult:
    """Bayesian comparison of two groups using PyMC.

    Models each group as Normal(mu, sigma) with weakly informative priors,
    then computes P(mu_a > mu_b) from the posterior.

    Args:
        group_a: Metric values for group A.
        group_b: Metric values for group B.
        rope: Region of Practical Equivalence bounds for the difference.
        num_samples: Number of posterior samples per chain.
        num_chains: Number of MCMC chains.
        seed: Random seed.

    Returns:
        BayesianResult with posterior probabilities and HDI.
    """
    try:
        import pymc as pm
    except ImportError:
        logger.warning("PyMC not installed; returning default BayesianResult")
        return BayesianResult()

    # Paired model: model the differences directly
    paired_diff = group_a - group_b
    diff_mean_obs = float(np.mean(paired_diff))
    diff_std_obs = float(np.std(paired_diff))
    if diff_std_obs < 1e-12:
        diff_std_obs = 1.0

    with pm.Model():
        # Priors on the difference distribution
        mu_diff = pm.Normal("mu_diff", mu=diff_mean_obs, sigma=diff_std_obs * 2)
        sigma_diff = pm.HalfNormal("sigma_diff", sigma=diff_std_obs * 2)

        # Likelihood on observed paired differences
        pm.Normal("obs_diff", mu=mu_diff, sigma=sigma_diff, observed=paired_diff)

        # Sample
        trace = pm.sample(
            draws=num_samples,
            chains=num_chains,
            random_seed=seed,
            progressbar=False,
            return_inferencedata=True,
        )

    # Extract posterior of the difference
    diff_samples = trace.posterior["mu_diff"].values.flatten()

    prob_a_greater = float(np.mean(diff_samples > 0))
    mean_diff = float(np.mean(diff_samples))

    # 94% HDI: the narrowest interval containing 94% of the samples
    ordered = np.sort(diff_samples)
    width = int(np.ceil(0.94 * len(ordered)))
    start = int(np.argmin(ordered[width - 1:] - ordered[: len(ordered) - width + 1]))
    hdi_lower = float(ordered[start])
    hdi_upper = float(ordered[start + width - 1])

    # ROPE probability
    prob_in_rope = float(np.mean((diff_samples >= rope[0]) & (diff_samples <= rope[1])))

    return BayesianResult(
        prob_a_greater=prob_a_greater,
        mean_diff_posterior=mean_diff,
        hdi_lower=hdi_lower,
        hdi_upper=hdi_upper,
        num_samples=len(diff_samples),
        rope_lower=rope[0],
        rope_upper=rope[1],
        prob_in_rope=prob_in_rope,
    )


# ---------------------------------------------------------------------------
# Combined comparison
# ---------------------------------------------------------------------------


def compare_groups(
    group_a: NDArray,
    group_b: NDArray,
    group_a_name: str = "A",
    group_b_name: str = "B",
    metric_name: str = "sharpe",
    run_bayesian: bool = False,
    bayesian_kwargs: dict[str, Any] | None = None,
) -> ComparisonResult:
    """Run all statistical tests comparing two groups.

    Args:
        group_a: Metric values for group A.
        group_b: Metric values for group B.
        group_a_name: Label for group A.
        group_b_name: Label for group B.
        metric_name: Name of the metric being compared.
        run_bayesian: Whether to run Bayesian comparison (slow).
        bayesian_kwargs: Additional kwargs for bayesian_comparison.

    Returns:
        ComparisonResult with all test results.
    """
    if len(group_a) != len(group_b):
        raise ValueError(
            f"compare_groups requires equal-length arrays (paired data): "
            f"{len(group_a)} != {len(group_b)}"
        )
    if len(group_a) < 2:
        raise ValueError("compare_groups requires at least 2 observations")

    result = ComparisonResult(
        group_a_name=group_a_name,
        group_b_name=group_b_name,
        metric_name=metric_name,
    )

    # Frequentist tests
    result.ttest = paired_ttest(group_a, group_b)
    result.wilcoxon = wilcoxon_test(group_a, group_b)
    result.bootstrap = bootstrap_ci(group_a, group_b)

    # Bayesian (optional)
    if run_bayesian:
        kwargs = bayesian_kwargs or {}
        result.bayesian = bayesian_comparison(group_a, group_b, **kwargs)

    return result


def format_comparison(result: ComparisonResult) -> str:
    """Format a ComparisonResult as a human-readable string for logging.

    Args:
        result: ComparisonResult to format.

    Returns:
        Multi-line string summarizing the comparison.
    """
    lines = [
        f"=== {result.group_a_name} vs {result.group_b_name} ({result.metric_name}) ===",
        f"  Paired t-test: t={result.ttest.statistic:.3f}, p={result.ttest.p_value:.4f}, "
        f"sig={result.ttest.significant}, d={result.ttest.effect_size:.3f} ({result.ttest.effect_size_label})",
        f"  Wilcoxon:      W={result.wilcoxon.statistic:.3f}, p={result.wilcoxon.p_value:.4f}, "
        f"sig={result.wilcoxon.significant}",
        f"  Bootstrap CI:  [{result.bootstrap.ci_lower:.4f}, {result.bootstrap.ci_upper:.4f}], "
        f"mean_diff={result.bootstrap.mean_diff:.4f}",
    ]

    if result.bayesian is not None:
        b = result.bayesian
        lines.append(
            f"  Bayesian:      P(A>B)={b.prob_a_greater:.3f}, "
            f"HDI=[{b.hdi_lower:.4f}, {b.hdi_upper:.4f}], "
            f"P(ROPE)={b.prob_in_rope:.3f}"
        )

    return "\n".join(lines)
