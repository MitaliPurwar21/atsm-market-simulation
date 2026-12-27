"""Baseline strategies for evaluation comparison.

Implements classical allocation strategies (buy-and-hold, risk parity), simple
rule-based approaches (trend-following, vol-targeting) and a wrapper that
evaluates a trained student from its checkpoint.

Each baseline implements BaselineStrategy and returns portfolio weights
of shape (num_assets + 1,) summing to 1.0 with all values >= 0.

Source: PLAN Part 9, lines 788-820
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from atsm.core.constants import MAX_SINGLE_ASSET_WEIGHT, MIN_CASH_WEIGHT
from atsm.core.types import PER_ASSET_DIM, PER_ASSET_L2_BOOK, TeacherType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_weights(weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Clip weights to [0, inf), then normalize to sum to 1.0.

    Args:
        weights: Raw weight vector.

    Returns:
        Normalized weight vector summing to 1.0 with all values >= 0.
    """
    w = np.clip(weights, 0.0, None)
    total = w.sum()
    if total < 1e-12:
        # Fallback to equal weight
        return np.ones_like(w) / len(w)
    return w / total


def _extract_price_history(
    observation: NDArray[np.float64],
    asset_idx: int,
    length: int = 50,
) -> NDArray[np.float64]:
    """Extract price history for an asset from observation vector.

    Args:
        observation: 769-dim observation vector.
        asset_idx: Asset index (0-4).
        length: Number of historical prices to extract.

    Returns:
        Price history array of the given length.
    """
    offset = asset_idx * PER_ASSET_DIM + PER_ASSET_L2_BOOK
    return observation[offset : offset + length].copy()


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BaselineStrategy(ABC):
    """Abstract baseline strategy for portfolio allocation.

    Attributes:
        num_assets: Number of tradeable assets (excluding cash).
        _action_dim: Total weight dimensions (num_assets + 1 for cash).
        rng: Per-strategy random number generator.
        train_seed: Training seed of learned strategies, otherwise None.
    """

    train_seed: int | None = None

    def __init__(self, num_assets: int = 5, seed: int = 42) -> None:
        """Initialize the baseline strategy.

        Args:
            num_assets: Number of assets (excluding cash).
            seed: Random seed for reproducibility.
        """
        self.num_assets = num_assets
        self._action_dim = num_assets + 1
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return portfolio weights.

        Args:
            observation: 769-dim market observation vector.

        Returns:
            Portfolio weights of shape (num_assets + 1,) summing to 1.0.
        """

    def reset(self) -> None:
        """Reset any internal state for a new episode."""

    @property
    def name(self) -> str:
        """Human-readable strategy name for logging and tables."""
        return self.__class__.__name__


# ===========================================================================
# Classical portfolio strategies (no learning)
# ===========================================================================


class BuyAndHold(BaselineStrategy):
    """Equal allocation at the start, never rebalanced.

    The environment trades towards the returned weights at every step, so
    holding means letting the target weights drift with prices. Returning
    constant weights would rebalance and be identical to EqualWeight.
    """

    def __init__(self, num_assets: int = 5, seed: int = 42) -> None:
        super().__init__(num_assets, seed)
        self._start_prices: NDArray[np.float64] | None = None

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the initial equal allocation, drifted with prices."""
        prices = np.array([
            _extract_price_history(observation, i)[-1]
            for i in range(self.num_assets)
        ])
        if self._start_prices is None:
            self._start_prices = prices
        holdings = np.ones(self._action_dim, dtype=np.float64)
        holdings[:-1] = prices / self._start_prices
        return _normalize_weights(holdings)

    def reset(self) -> None:
        """Forget the entry prices."""
        self._start_prices = None


class EqualWeight(BaselineStrategy):
    """Rebalance to equal weights every step."""

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return uniform weights."""
        return np.ones(self._action_dim, dtype=np.float64) / self._action_dim


class RiskParity(BaselineStrategy):
    """Weight inversely proportional to rolling volatility.

    Uses 20-step rolling volatility from price history. Cash receives
    MIN_CASH_WEIGHT, remaining allocation is distributed inversely
    proportional to asset volatilities.
    """

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute risk-parity weights from price history."""
        vols = np.zeros(self.num_assets, dtype=np.float64)
        for i in range(self.num_assets):
            prices = _extract_price_history(observation, i, 50)
            # Use last 20 prices for rolling vol
            recent = prices[-20:]
            if len(recent) > 1 and np.all(recent > 0):
                returns = np.diff(recent) / recent[:-1]
                vols[i] = max(float(np.std(returns)), 1e-10)
            else:
                vols[i] = 1e-10

        # Inverse volatility weighting
        inv_vol = 1.0 / vols
        asset_weights = inv_vol / inv_vol.sum() * (1.0 - MIN_CASH_WEIGHT)

        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[:self.num_assets] = asset_weights
        weights[-1] = MIN_CASH_WEIGHT
        return _normalize_weights(weights)


class MinVariance(BaselineStrategy):
    """Long-only minimum variance portfolio using regularized inverse covariance.

    Estimates covariance from 50-step rolling returns with Tikhonov
    regularization (cov + 1e-6 * I) to handle near-singular matrices.
    Negative weights are clipped to zero (long-only constraint).
    Falls back to equal weight if inversion still fails.
    """

    _REGULARIZATION: float = 1e-6

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute long-only minimum variance weights."""
        returns_list = []
        for i in range(self.num_assets):
            prices = _extract_price_history(observation, i, 50)
            if len(prices) > 1 and np.all(prices > 0):
                rets = np.diff(prices) / prices[:-1]
                returns_list.append(rets)
            else:
                returns_list.append(np.zeros(49, dtype=np.float64))

        returns_matrix = np.column_stack(returns_list)
        cov = np.cov(returns_matrix, rowvar=False)
        cov += self._REGULARIZATION * np.eye(self.num_assets)

        try:
            inv_cov = np.linalg.inv(cov)
            ones = np.ones(self.num_assets, dtype=np.float64)
            raw = inv_cov @ ones
            raw = np.clip(raw, 0.0, None)
            total = raw.sum()
            if total < 1e-12:
                raise np.linalg.LinAlgError("Zero sum")
            asset_weights = raw / total * (1.0 - MIN_CASH_WEIGHT)
        except np.linalg.LinAlgError:
            asset_weights = np.ones(self.num_assets, dtype=np.float64) / self.num_assets * (1.0 - MIN_CASH_WEIGHT)

        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[:self.num_assets] = asset_weights
        weights[-1] = MIN_CASH_WEIGHT
        return _normalize_weights(weights)


class MaxSharpe(BaselineStrategy):
    """Long-only maximum Sharpe ratio portfolio (analytical solution).

    Uses w = inv(Sigma) * mu with Tikhonov regularization, then clips
    negative weights to zero (long-only constraint). Falls back to
    equal weight if covariance is singular or expected returns are all zero.
    """

    _REGULARIZATION: float = 1e-6

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute long-only max-Sharpe weights from rolling estimates."""
        returns_list = []
        for i in range(self.num_assets):
            prices = _extract_price_history(observation, i, 50)
            if len(prices) > 1 and np.all(prices > 0):
                rets = np.diff(prices) / prices[:-1]
                returns_list.append(rets)
            else:
                returns_list.append(np.zeros(49, dtype=np.float64))

        returns_matrix = np.column_stack(returns_list)
        mu = np.mean(returns_matrix, axis=0)
        cov = np.cov(returns_matrix, rowvar=False)
        cov += self._REGULARIZATION * np.eye(self.num_assets)

        try:
            inv_cov = np.linalg.inv(cov)
            raw = inv_cov @ mu
            raw = np.clip(raw, 0.0, None)
            total = raw.sum()
            if total < 1e-12:
                raise np.linalg.LinAlgError("Zero sum")
            asset_weights = raw / total * (1.0 - MIN_CASH_WEIGHT)
        except np.linalg.LinAlgError:
            asset_weights = np.ones(self.num_assets, dtype=np.float64) / self.num_assets * (1.0 - MIN_CASH_WEIGHT)

        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[:self.num_assets] = asset_weights
        weights[-1] = MIN_CASH_WEIGHT
        return _normalize_weights(weights)


class MomentumBaseline(BaselineStrategy):
    """Allocate proportionally to positive 20-step momentum.

    Overweights assets with positive recent returns and underweights
    those with negative returns.
    """

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute momentum-weighted allocation."""
        signals = np.zeros(self.num_assets, dtype=np.float64)
        for i in range(self.num_assets):
            prices = _extract_price_history(observation, i, 50)
            recent = prices[-20:]
            if len(recent) >= 2 and recent[0] > 0:
                signals[i] = (recent[-1] - recent[0]) / recent[0]

        # Clip to positive only (long-only)
        signals = np.clip(signals, 0.0, None)
        total_signal = signals.sum()

        if total_signal < 1e-12:
            asset_weights = np.ones(self.num_assets, dtype=np.float64) / self.num_assets * (1.0 - MIN_CASH_WEIGHT)
        else:
            asset_weights = signals / total_signal * (1.0 - MIN_CASH_WEIGHT)

        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[:self.num_assets] = asset_weights
        weights[-1] = MIN_CASH_WEIGHT
        return _normalize_weights(weights)


class MeanReversionBaseline(BaselineStrategy):
    """Overweight fallen assets, underweight risen assets.

    Opposite of momentum: allocates inversely to recent returns.
    """

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute mean-reversion-weighted allocation."""
        signals = np.zeros(self.num_assets, dtype=np.float64)
        for i in range(self.num_assets):
            prices = _extract_price_history(observation, i, 50)
            recent = prices[-20:]
            if len(recent) >= 2 and recent[0] > 0:
                # Negative momentum = positive signal for mean reversion
                signals[i] = -(recent[-1] - recent[0]) / recent[0]

        signals = np.clip(signals, 0.0, None)
        total_signal = signals.sum()

        if total_signal < 1e-12:
            asset_weights = np.ones(self.num_assets, dtype=np.float64) / self.num_assets * (1.0 - MIN_CASH_WEIGHT)
        else:
            asset_weights = signals / total_signal * (1.0 - MIN_CASH_WEIGHT)

        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[:self.num_assets] = asset_weights
        weights[-1] = MIN_CASH_WEIGHT
        return _normalize_weights(weights)


class AllCash(BaselineStrategy):
    """100% cash, zero market exposure."""

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return all-cash allocation."""
        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[-1] = 1.0
        return weights


# ===========================================================================
# Trained student
# ===========================================================================


STUDENT_LABELS: dict[TeacherType, str] = {
    TeacherType.PPO: "Student (learned teacher)",
    TeacherType.BAYESIAN: "Student (Bayesian teacher)",
    TeacherType.RANDOM: "Student (random teacher)",
    TeacherType.NONE: "Student (no teacher)",
}


class TrainedStudent(BaselineStrategy):
    """Student policy loaded from a training checkpoint.

    Acts with the mean of its Dirichlet policy, so results do not depend on
    action sampling. The LSTM state carries over between steps and is cleared
    at the start of each episode.

    Attributes:
        name: Label of the training condition, e.g. "Student (no teacher)".
        train_seed: Seed the student was trained with.
    """

    def __init__(
        self, network: torch.nn.Module, name: str, train_seed: int
    ) -> None:
        """Wrap a trained network.

        Args:
            network: Trained AssetTemporalTransformer.
            name: Label used in result tables.
            train_seed: Seed the student was trained with.
        """
        super().__init__(network.num_assets, train_seed)
        self._network = network.eval()
        self._name = name
        self.train_seed = train_seed
        self._lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> TrainedStudent:
        """Load a student from a checkpoint written by scripts/train.py.

        The network size, teacher type and seed are read from the config
        stored in the checkpoint. Only load checkpoints you trust: they are
        unpickled.

        Args:
            path: Checkpoint file.

        Returns:
            The trained student.
        """
        from atsm.agents.student.transformer import AssetTemporalTransformer

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        # Checkpoints from before the option existed were trained on raw inputs.
        if "normalize_observations" not in vars(config.student):
            config.student.normalize_observations = False
        if "observe_portfolio" not in vars(config.student):
            config.student.observe_portfolio = True
        network = AssetTemporalTransformer.from_config(
            config.student, config.market.num_assets
        )
        network.load_state_dict(checkpoint["student_state_dict"])
        return cls(network, STUDENT_LABELS[config.teacher.type], config.seed)

    @property
    def name(self) -> str:
        """Label of the training condition."""
        return self._name

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the mean action of the policy."""
        obs = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            weights, self._lstm_state = self._network.get_mean_action(
                obs, self._lstm_state
            )
        return _normalize_weights(weights.squeeze(0).numpy().astype(np.float64))

    def reset(self) -> None:
        """Clear the LSTM state."""
        self._lstm_state = None


# ===========================================================================
# Simple rule-based strategies
# ===========================================================================


class RandomWeight(BaselineStrategy):
    """Random Dirichlet weights each step.

    Uses a seed-controlled RNG for reproducibility across evaluations.
    """

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return random Dirichlet-sampled weights."""
        return self.rng.dirichlet(np.ones(self._action_dim)).astype(np.float64)


class VolatilityTargeting(BaselineStrategy):
    """Target 10% annualized portfolio volatility.

    Scales asset positions inversely with realized volatility so that
    the portfolio's expected annual vol stays near the target.
    """

    TARGET_VOL: float = 0.10  # 10% annualized

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute vol-targeting weights."""
        vols = np.zeros(self.num_assets, dtype=np.float64)
        for i in range(self.num_assets):
            prices = _extract_price_history(observation, i, 50)
            recent = prices[-20:]
            if len(recent) > 1 and np.all(recent > 0):
                returns = np.diff(recent) / recent[:-1]
                vols[i] = max(float(np.std(returns)), 1e-10)
            else:
                vols[i] = 1e-10

        # Annualize daily vol
        annual_vols = vols * np.sqrt(252)

        # Target weight = target_vol / asset_vol, equal across assets
        raw_weights = self.TARGET_VOL / (annual_vols * self.num_assets)
        raw_weights = np.clip(raw_weights, 0.0, MAX_SINGLE_ASSET_WEIGHT)

        # Cash = remainder
        asset_total = min(raw_weights.sum(), 1.0 - MIN_CASH_WEIGHT)
        if raw_weights.sum() > 1e-12:
            raw_weights = raw_weights / raw_weights.sum() * asset_total

        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[:self.num_assets] = raw_weights
        weights[-1] = 1.0 - raw_weights.sum()
        return _normalize_weights(weights)


class TrendFollowing(BaselineStrategy):
    """Long assets above 50-step moving average, underweight below.

    Assets trading above their moving average get positive allocation;
    those below get zero. Remainder goes to cash.
    """

    def get_weights(
        self, observation: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute trend-following weights."""
        signals = np.zeros(self.num_assets, dtype=np.float64)
        for i in range(self.num_assets):
            prices = _extract_price_history(observation, i, 50)
            if len(prices) >= 2:
                ma = float(np.mean(prices))
                current = float(prices[-1])
                if ma > 0:
                    # Positive signal if above MA
                    signals[i] = max(0.0, (current - ma) / ma)

        total_signal = signals.sum()
        if total_signal < 1e-12:
            # No trend -> go to cash
            weights = np.zeros(self._action_dim, dtype=np.float64)
            weights[-1] = 1.0
            return weights

        asset_weights = signals / total_signal * (1.0 - MIN_CASH_WEIGHT)

        weights = np.zeros(self._action_dim, dtype=np.float64)
        weights[:self.num_assets] = asset_weights
        weights[-1] = MIN_CASH_WEIGHT
        return _normalize_weights(weights)


# ===========================================================================
# Registry
# ===========================================================================


def get_all_baselines(
    num_assets: int = 5,
    seed: int = 42,
) -> list[BaselineStrategy]:
    """Return all baseline strategies.

    Args:
        num_assets: Number of assets (excluding cash).
        seed: Base random seed (incremented per strategy for diversity).

    Returns:
        List of BaselineStrategy instances.
    """
    return [
        BuyAndHold(num_assets, seed),
        EqualWeight(num_assets, seed),
        RiskParity(num_assets, seed),
        MinVariance(num_assets, seed),
        MaxSharpe(num_assets, seed),
        MomentumBaseline(num_assets, seed),
        MeanReversionBaseline(num_assets, seed),
        AllCash(num_assets, seed),
        RandomWeight(num_assets, seed),
        VolatilityTargeting(num_assets, seed),
        TrendFollowing(num_assets, seed),
    ]
