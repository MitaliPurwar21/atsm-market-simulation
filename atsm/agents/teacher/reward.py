"""Teacher reward: Zone of Proximal Development (ZPD).

teacher_reward = 0.5 * improvement + 0.3 * difficulty + 0.2 * diversity

Component 1 — Improvement: max(sharpe_after - sharpe_before, 0.0)
Component 2 — Difficulty: Gaussian ZPD around annealing target
Component 3 — Diversity: 1 - max(cosine_similarity with last 20 configs)

All components are normalized using Welford's running statistics to prevent
teacher policy collapse from noisy reward signals.

Source: PLAN Part 6, lines 559-612
"""

from __future__ import annotations

import logging
import math
from collections import deque

import numpy as np
from numpy.typing import NDArray

from atsm.core.constants import (
    COLLAPSE_ENTROPY_MULTIPLIER,
    COLLAPSE_ENTROPY_THRESHOLD,
    COLLAPSE_PATIENCE,
    REWARD_NORMALIZATION_CLAMP,
    ZPD_DIFFICULTY_WEIGHT,
    ZPD_DIVERSITY_WEIGHT,
    ZPD_DIVERSITY_WINDOW,
    ZPD_IMPROVEMENT_WEIGHT,
    ZPD_SIGMA,
    ZPD_TARGET_BASE,
    ZPD_TARGET_SLOPE,
)

logger = logging.getLogger(__name__)


class WelfordNormalizer:
    """Online running mean/variance using Welford's algorithm.

    Used to normalize each reward component independently, preventing
    one noisy component from dominating the teacher's learning signal.

    Source: PLAN Part 6, lines 593-597
    """

    def __init__(self) -> None:
        """Initialize with no observations."""
        self.mean: float = 0.0
        self._m2: float = 0.0  # Welford's running sum of squared deviations
        self.count: float = 0.0

    def update(self, value: float) -> None:
        """Update running statistics with a new observation.

        Uses Welford's online algorithm to track mean and M2.

        Args:
            value: New raw reward component value.
        """
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self._m2 += delta * delta2

    def normalize(self, value: float) -> float:
        """Normalize a value using running statistics.

        Uses Bessel-corrected sample variance (n-1 denominator).

        Args:
            value: Raw reward component value.

        Returns:
            Normalized value: (value - mean) / max(sqrt(var), clamp).
        """
        if self.count < 2:
            return 0.0
        var = self._m2 / (self.count - 1)
        std = max(math.sqrt(max(var, 0.0)), REWARD_NORMALIZATION_CLAMP)
        return (value - self.mean) / std


class TeacherRewardCalculator:
    """Computes the teacher's ZPD reward with normalization.

    Tracks:
    - Recent student Sharpe ratios for improvement calculation
    - Recent config vectors for diversity calculation
    - Running normalization statistics per component
    - Collapse detection via entropy monitoring
    - Adaptive ZPD progress that rolls back when student degrades

    Source: PLAN Part 6, lines 559-612

    Attributes:
        burn_in_complete: Whether the burn-in phase (50 iterations) is done.
        entropy_coeff: Current entropy coefficient (may be doubled on collapse).
    """

    def __init__(
        self,
        burn_in_iterations: int = 50,
        improvement_weight: float | None = None,
        difficulty_weight: float | None = None,
        diversity_weight: float | None = None,
        zpd_target_base: float | None = None,
        zpd_target_slope: float | None = None,
        zpd_sigma: float | None = None,
        entropy_coeff: float | None = None,
        collapse_entropy_threshold: float | None = None,
        collapse_patience: int | None = None,
        # --- Adaptive ZPD rollback parameters ---
        rollback_threshold: float = 0.6,
        rollback_step: float = 0.05,
        rollback_cooldown: int = 50,
    ) -> None:
        """Initialize the reward calculator.

        Args:
            burn_in_iterations: Number of iterations before teacher backprop.
            improvement_weight: Weight for improvement component. Falls back to constants.py.
            difficulty_weight: Weight for difficulty component. Falls back to constants.py.
            diversity_weight: Weight for diversity component. Falls back to constants.py.
            zpd_target_base: Base target Sharpe for difficulty. Falls back to constants.py.
            zpd_target_slope: Slope for target annealing. Falls back to constants.py.
            zpd_sigma: Gaussian sigma for difficulty. Falls back to constants.py.
            entropy_coeff: Initial entropy coefficient. Falls back to 0.05.
            collapse_entropy_threshold: Entropy below this triggers collapse count.
            collapse_patience: Iterations of low entropy before doubling coeff.
            rollback_threshold: Fraction of best Sharpe drop that triggers rollback.
                E.g. 0.3 means rollback if current Sharpe < 0.7 * best_sharpe.
            rollback_step: How much to reduce adaptive_progress on each rollback.
                E.g. 0.05 means reduce by 5% of total progress range.
            rollback_cooldown: Minimum iterations between rollbacks to prevent thrashing.
        """
        self._burn_in_iterations = burn_in_iterations
        self._improvement_weight = improvement_weight if improvement_weight is not None else ZPD_IMPROVEMENT_WEIGHT
        self._difficulty_weight = difficulty_weight if difficulty_weight is not None else ZPD_DIFFICULTY_WEIGHT
        self._diversity_weight = diversity_weight if diversity_weight is not None else ZPD_DIVERSITY_WEIGHT
        self._zpd_target_base = zpd_target_base if zpd_target_base is not None else ZPD_TARGET_BASE
        self._zpd_target_slope = zpd_target_slope if zpd_target_slope is not None else ZPD_TARGET_SLOPE
        self._zpd_sigma = zpd_sigma if zpd_sigma is not None else ZPD_SIGMA
        self._collapse_entropy_threshold = collapse_entropy_threshold if collapse_entropy_threshold is not None else COLLAPSE_ENTROPY_THRESHOLD
        self._collapse_patience = collapse_patience if collapse_patience is not None else COLLAPSE_PATIENCE
        self._iteration: int = 0
        self.burn_in_complete: bool = False

        # Recent student performance for improvement calculation
        self._sharpe_history: deque[float] = deque(maxlen=20)

        # Recent config vectors for diversity calculation
        self._config_history: deque[NDArray[np.float64]] = deque(
            maxlen=ZPD_DIVERSITY_WINDOW
        )

        # Per-component normalizers (Welford's online algorithm)
        self._improvement_norm = WelfordNormalizer()
        self._difficulty_norm = WelfordNormalizer()
        self._diversity_norm = WelfordNormalizer()

        # Collapse detection
        self._low_entropy_count: int = 0
        self.entropy_coeff: float = entropy_coeff if entropy_coeff is not None else 0.05

        # --- Adaptive ZPD rollback state ---
        self._rollback_threshold = rollback_threshold
        self._rollback_step = rollback_step
        self._rollback_cooldown = rollback_cooldown
        self._progress_ceiling: float = 0.0    # hard cap; lowered on rollback, raised on recovery
        self._best_rolling_sharpe: float = -math.inf
        self._iters_since_rollback: int = 0

    def _update_adaptive_progress(
        self, training_progress: float, rolling_sharpe: float
    ) -> float:
        """Update and return adaptive ZPD progress with rollback logic.

        Normally advances with training_progress. If student Sharpe drops
        more than rollback_threshold * best_sharpe, rolls back adaptive_progress
        by rollback_step to reduce curriculum difficulty.

        Args:
            training_progress: Raw training fraction [0, 1].
            rolling_sharpe: Current rolling mean Sharpe of student.

        Returns:
            Adaptive progress value to use for ZPD target calculation.
        """
        self._iters_since_rollback += 1

        # Update best Sharpe (only after burn-in to avoid noise)
        if self.burn_in_complete and len(self._sharpe_history) >= 20 and rolling_sharpe > self._best_rolling_sharpe:
            self._best_rolling_sharpe = rolling_sharpe

        # Check for degradation — trigger rollback if:
        # 1. We have a meaningful best Sharpe baseline
        # 2. Current Sharpe has dropped significantly below best
        # 3. Cooldown has elapsed to prevent thrashing
        if (
            self.burn_in_complete
            and self._best_rolling_sharpe > 0.1          # meaningful baseline
            and rolling_sharpe < (1.0 - self._rollback_threshold) * self._best_rolling_sharpe
            and self._iters_since_rollback >= self._rollback_cooldown
        ):
            old_ceiling = self._progress_ceiling
            self._progress_ceiling = max(0.0, self._progress_ceiling - self._rollback_step)
            self._iters_since_rollback = 0
            logger.warning(
                "ZPD rollback triggered: rolling_sharpe=%.3f < %.1f%% of best=%.3f. "
                "progress_ceiling: %.3f -> %.3f",
                rolling_sharpe,
                (1.0 - self._rollback_threshold) * 100,
                self._best_rolling_sharpe,
                old_ceiling,
                self._progress_ceiling,
            )
        else:
            # Gradually raise ceiling back toward training_progress
            # (recover at half the rollback_step rate to be conservative)
            # Only advance ceiling when student is performing reasonably well
            # Freeze ceiling during poor performance to prevent difficulty creep
            current_mean = float(np.mean(list(self._sharpe_history))) if len(self._sharpe_history) >= 20 else 0.5
            if current_mean > 0.3:
                # Student doing well — advance ceiling quickly
                self._progress_ceiling = min(training_progress, self._progress_ceiling + self._rollback_step * 3.0)
            elif current_mean > 0.0:
                # Student marginally positive — advance slowly
                self._progress_ceiling = min(training_progress, self._progress_ceiling + self._rollback_step)
            # else: ceiling frozen — student struggling, don't increase difficulty

        return min(training_progress, self._progress_ceiling)

    def compute(
        self,
        student_episode_sharpe: float,
        config_vector: NDArray[np.float64],
        training_progress: float,
        curriculum_entropy: float | None = None,
        reference_improvement: float | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Compute the teacher's ZPD reward.

        Args:
            student_episode_sharpe: Student's Sharpe ratio from this episode.
            config_vector: The 27-dim config used for this episode.
            training_progress: Fraction of training complete [0, 1].
            curriculum_entropy: Shannon entropy of teacher's discrete actions
                (for collapse detection). None to skip detection.
            reference_improvement: Change of the student's Sharpe ratio on
                fixed reference markets during this iteration. If None, the
                change of the rolling training Sharpe ratio is used, which also
                rises when the teacher picks easier markets.

        Returns:
            Tuple of (reward, info_dict):
                reward: Scalar teacher reward (0.0 during burn-in).
                info_dict: Raw and normalized component values for logging.

        Source: PLAN Part 6, lines 559-612
        """
        self._iteration += 1
        self.burn_in_complete = self._iteration > self._burn_in_iterations

        # --- Component 1: Improvement Signal ---
        # max(sharpe_after - sharpe_before, 0.0)
        # Source: PLAN Part 6, lines 562-566
        if len(self._sharpe_history) > 0:
            sharpe_before = float(np.mean(list(self._sharpe_history)))
        else:
            sharpe_before = 0.0

        self._sharpe_history.append(student_episode_sharpe)
        sharpe_after = float(np.mean(list(self._sharpe_history)))
        if reference_improvement is not None:
            raw_improvement = reference_improvement
        else:
            raw_improvement = max(sharpe_after - sharpe_before, 0.0)

        # Rolling Sharpe for adaptive progress (use current window mean)
        rolling_sharpe = sharpe_after

        # --- Component 2: Difficulty Signal (Gaussian ZPD) ---
        # Target = student's recent average Sharpe minus a margin: the preferred
        # market is one where the student does somewhat worse than usual. A
        # target above the average would reward easier markets. Falls back to a
        # progress-based target until the history window is full.
        # Source: PLAN Part 6, lines 568-574
        zpd_margin = self._zpd_target_base + self._zpd_target_slope * training_progress
        if len(self._sharpe_history) >= 20:
            target = rolling_sharpe - zpd_margin
        else:
            # Burn-in: not enough history, use original progress-based target
            target = zpd_margin
        adaptive_progress = training_progress  # kept for logging compatibility
        raw_difficulty = math.exp(
            -((student_episode_sharpe - target) ** 2) / (2 * self._zpd_sigma**2)
        )

        # --- Component 3: Diversity Signal ---
        # diversity = 1 - max(cosine_similarity with last 20 configs)
        # Source: PLAN Part 6, lines 576-580
        raw_diversity = self._compute_diversity(config_vector)
        self._config_history.append(config_vector.copy())

        # --- Update normalizers ---
        self._improvement_norm.update(raw_improvement)
        self._difficulty_norm.update(raw_difficulty)
        self._diversity_norm.update(raw_diversity)

        # --- Normalize ---
        norm_improvement = self._improvement_norm.normalize(raw_improvement)
        norm_difficulty = self._difficulty_norm.normalize(raw_difficulty)
        norm_diversity = self._diversity_norm.normalize(raw_diversity)

        # --- Combined reward ---
        # Source: PLAN Part 6, line 597
        reward = (
            self._improvement_weight * norm_improvement
            + self._difficulty_weight * norm_difficulty
            + self._diversity_weight * norm_diversity
        )

        # --- Burn-in guard ---
        # Source: PLAN Part 6, lines 599-603
        if not self.burn_in_complete:
            reward = 0.0  # collect statistics only, no backprop

        # --- Collapse detection ---
        # Source: PLAN Part 6, lines 605-607
        if curriculum_entropy is not None:
            self._check_collapse(curriculum_entropy)

        return reward, {
            "raw_improvement": raw_improvement,
            "raw_difficulty": raw_difficulty,
            "raw_diversity": raw_diversity,
            "norm_improvement": norm_improvement,
            "norm_difficulty": norm_difficulty,
            "norm_diversity": norm_diversity,
            "zpd_target": target,
            "zpd_adaptive_progress": adaptive_progress,
            "zpd_best_sharpe": self._best_rolling_sharpe,
            "student_sharpe": student_episode_sharpe,
            "training_progress": training_progress,
            "burn_in_complete": float(self.burn_in_complete),
        }

    def _compute_diversity(self, config_vector: NDArray[np.float64]) -> float:
        """Compute diversity as 1 - max cosine similarity with recent configs.

        Args:
            config_vector: Current 27-dim config vector.

        Returns:
            Diversity score in [0, 1]. Higher = more novel config.

        Source: PLAN Part 6, lines 576-580
        """
        if len(self._config_history) == 0:
            return 1.0  # first config is maximally diverse

        norm_current = np.linalg.norm(config_vector)
        if norm_current < 1e-10:
            return 1.0

        max_sim = -1.0
        for past in self._config_history:
            norm_past = np.linalg.norm(past)
            if norm_past < 1e-10:
                continue
            sim = float(np.dot(config_vector, past) / (norm_current * norm_past))
            max_sim = max(max_sim, sim)

        if max_sim < -1.0:
            return 1.0

        return 1.0 - max(max_sim, 0.0)

    def _check_collapse(self, entropy: float) -> None:
        """Check for teacher policy collapse via entropy monitoring.

        If entropy stays below threshold for too many consecutive iterations,
        double the entropy coefficient to encourage exploration.

        Source: PLAN Part 6, lines 605-607

        Args:
            entropy: Current Shannon entropy of discrete action distributions.
        """
        if entropy < self._collapse_entropy_threshold:
            self._low_entropy_count += 1
            if self._low_entropy_count >= self._collapse_patience:
                old_coeff = self.entropy_coeff
                self.entropy_coeff *= COLLAPSE_ENTROPY_MULTIPLIER
                logger.warning(
                    "Teacher collapse detected (entropy=%.3f < %.3f for %d iters). "
                    "Increasing entropy_coeff: %.4f -> %.4f",
                    entropy,
                    self._collapse_entropy_threshold,
                    self._low_entropy_count,
                    old_coeff,
                    self.entropy_coeff,
                )
                self._low_entropy_count = 0
        else:
            self._low_entropy_count = 0

    def reset(self) -> None:
        """Reset for a new training run."""
        self._iteration = 0
        self.burn_in_complete = False
        self._sharpe_history.clear()
        self._config_history.clear()
        self._improvement_norm = WelfordNormalizer()
        self._difficulty_norm = WelfordNormalizer()
        self._diversity_norm = WelfordNormalizer()
        self._low_entropy_count = 0
        self.entropy_coeff = 0.05
        # Reset adaptive ZPD state
        self._progress_ceiling = 0.0
        self._best_rolling_sharpe = -math.inf
        self._iters_since_rollback = 0
