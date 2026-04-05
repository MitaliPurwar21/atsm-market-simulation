"""Correlated GBM price process with regime modulation and shock injection.

Implements the fundamental price dynamics for all assets:
- Geometric Brownian Motion with Ito correction
- Correlated noise via Cholesky decomposition
- Higham (2002) nearest correlation matrix projection
- Markov regime state machine (BULL/BEAR/CRISIS)
- Shock injection with volatility decay

Source: PLAN Part 3, lines 182-227
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from atsm.core.constants import (
    CRISIS_CORRELATION_FLOOR,
    GBM_DT,
    HIGHAM_CONVERGENCE_TOL,
    HIGHAM_EPSILON,
    HIGHAM_MAX_ITERATIONS,
    REGIME_CORRELATION_MULTIPLIER,
    REGIME_DRIFT_MULTIPLIER,
    REGIME_VOLATILITY_MULTIPLIER,
)
from atsm.core.types import (
    CorrelationMatrix,
    MarketConfig,
    Regime,
    Shock,
    TransitionMatrix,
)

logger = logging.getLogger(__name__)


# ===========================================================================
# Higham (2002) Nearest Correlation Matrix
# ===========================================================================


def higham_nearest_correlation(
    raw_matrix: NDArray[np.float64],
    max_iterations: int = HIGHAM_MAX_ITERATIONS,
    tol: float = HIGHAM_CONVERGENCE_TOL,
    epsilon: float = HIGHAM_EPSILON,
) -> CorrelationMatrix:
    """Project a raw symmetric matrix to the nearest valid correlation matrix.

    Uses the Higham (2002) alternating projections algorithm:
    1. Eigen-decompose and zero out negative eigenvalues (PSD cone)
    2. Set diagonal to 1.0 (unit-diagonal set)
    3. Repeat until convergence
    4. Add epsilon to diagonal for strict positive definiteness

    Args:
        raw_matrix: Symmetric matrix with values roughly in [-1, 1].
        max_iterations: Maximum projection iterations.
        tol: Convergence tolerance on Frobenius norm change.
        epsilon: Small value added to diagonal for strict PSD.

    Returns:
        A valid positive-definite correlation matrix.

    Source: Higham (2002); PLAN Part 3, lines 195-202
    """
    n = raw_matrix.shape[0]
    X = raw_matrix.copy()
    Y = raw_matrix.copy()
    delta_S = np.zeros_like(X)

    for iteration in range(max_iterations):
        # Dykstra's correction
        R = X - delta_S

        # Project onto PSD cone: zero out negative eigenvalues
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        X_new = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        delta_S = X_new - R

        # Project onto unit-diagonal set
        Y_prev = Y.copy()
        Y = X_new.copy()
        np.fill_diagonal(Y, 1.0)

        # Check convergence
        diff = np.linalg.norm(Y - Y_prev, "fro")
        if diff < tol:
            logger.debug(
                "Higham converged in %d iterations (diff=%.2e)",
                iteration + 1,
                diff,
            )
            break

        X = Y.copy()
    else:
        logger.debug(
            "Higham reached max iterations (%d), diff=%.2e",
            max_iterations,
            diff,
        )

    # Add epsilon for strict positive definiteness
    result = Y + epsilon * np.eye(n, dtype=np.float64)
    # Re-normalize diagonal to 1.0 after epsilon addition
    d = np.sqrt(np.diag(result))
    result = result / np.outer(d, d)

    return np.asarray(result, dtype=np.float64)


# ===========================================================================
# Regime State Machine
# ===========================================================================


class RegimeStateMachine:
    """Markov chain regime state machine (BULL/BEAR/CRISIS).

    Manages regime transitions and provides drift/volatility/correlation
    modifiers based on the current regime.

    Attributes:
        current_regime: The active regime.
        transition_matrix: 3x3 Markov transition probabilities.

    Source: PLAN Part 3, lines 204-219
    """

    def __init__(
        self,
        initial_regime: Regime = Regime.BULL,
        transition_matrix: TransitionMatrix | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialize the regime state machine.

        Args:
            initial_regime: Starting regime.
            transition_matrix: 3x3 row-stochastic transition matrix.
                If None, uses the default from the master plan.
            rng: Random number generator for transitions.
        """
        self.current_regime = initial_regime
        self.transition_matrix: TransitionMatrix
        if transition_matrix is not None:
            self.transition_matrix = transition_matrix
        else:
            self.transition_matrix = np.array(
                [
                    [0.998, 0.0015, 0.0005],
                    [0.002, 0.997, 0.001],
                    [0.001, 0.004, 0.995],
                ],
                dtype=np.float64,
            )
        self._rng = rng or np.random.default_rng(42)

    def step(self) -> Regime:
        """Advance one time step, potentially transitioning to a new regime.

        Returns:
            The regime after this step's transition.
        """
        probs = self.transition_matrix[self.current_regime]
        new_regime = self._rng.choice(3, p=probs)
        self.current_regime = Regime(new_regime)
        return self.current_regime

    def get_drift_multiplier(self) -> float:
        """Get the drift modifier for the current regime.

        Returns:
            Multiplicative drift modifier.
        """
        return float(REGIME_DRIFT_MULTIPLIER[self.current_regime])

    def get_volatility_multiplier(self) -> float:
        """Get the volatility modifier for the current regime.

        Returns:
            Multiplicative volatility modifier.
        """
        return float(REGIME_VOLATILITY_MULTIPLIER[self.current_regime])

    def apply_correlation_modifier(
        self, base_corr: CorrelationMatrix
    ) -> CorrelationMatrix:
        """Apply regime-dependent correlation modification.

        BULL: base correlations unchanged
        BEAR: 1.2x base correlations (off-diagonal)
        CRISIS: all off-diagonal correlations forced to >= 0.9

        Args:
            base_corr: The base correlation matrix.

        Returns:
            Modified correlation matrix.

        Source: PLAN Part 3, lines 207-210
        """
        n = base_corr.shape[0]

        if self.current_regime == Regime.CRISIS:
            # CRISIS: force all correlations to 0.9+
            modified = base_corr.copy()
            for i in range(n):
                for j in range(n):
                    if i != j:
                        modified[i, j] = max(modified[i, j], CRISIS_CORRELATION_FLOOR)
            np.fill_diagonal(modified, 1.0)
            return modified

        # BULL or BEAR: multiply off-diagonal by regime factor
        multiplier = float(REGIME_CORRELATION_MULTIPLIER[self.current_regime])
        modified = base_corr.copy()
        for i in range(n):
            for j in range(n):
                if i != j:
                    modified[i, j] = np.clip(modified[i, j] * multiplier, -1.0, 1.0)
        np.fill_diagonal(modified, 1.0)
        return modified

    def reset(self, initial_regime: Regime = Regime.BULL) -> None:
        """Reset the regime to its initial state.

        Args:
            initial_regime: The regime to reset to.
        """
        self.current_regime = initial_regime


# ===========================================================================
# Shock Manager
# ===========================================================================


class ShockManager:
    """Manages shock injection and volatility decay.

    Shocks apply an immediate price multiplier and a temporary volatility
    multiplier that linearly decays back to 1.0 over the shock's duration.

    Source: PLAN Part 3, lines 221-227
    """

    def __init__(self, shocks: list[Shock] | None = None) -> None:
        """Initialize the shock manager.

        Args:
            shocks: Pre-scheduled shock events.
        """
        self._shocks = list(shocks) if shocks else []
        # Track active volatility effects per asset.
        # Each entry: (multiplier, hold_remaining, decay_remaining, decay_total)
        # Phase 1 (hold): full multiplier for hold_remaining steps
        # Phase 2 (decay): linearly decay to 1.0 over decay_total steps
        # Source: PLAN Part 3, lines 225-226
        self._active_vol_effects: dict[int, list[tuple[float, int, int, int]]] = {}

    def get_price_multipliers(
        self, timestep: int, num_assets: int
    ) -> NDArray[np.float64]:
        """Get price multipliers for shocks firing at this timestep.

        Args:
            timestep: Current step number.
            num_assets: Number of assets.

        Returns:
            Array of shape (num_assets,) with multiplicative price adjustments.
            Default is 1.0 (no change).
        """
        multipliers = np.ones(num_assets, dtype=np.float64)

        for shock in self._shocks:
            if shock.timestep == timestep:
                for asset_id in shock.affected_asset_ids:
                    multipliers[asset_id] *= 1.0 + shock.magnitude
                    # Start volatility effect
                    if asset_id not in self._active_vol_effects:
                        self._active_vol_effects[asset_id] = []
                    self._active_vol_effects[asset_id].append(
                        (
                            shock.volatility_multiplier,
                            shock.duration_steps,  # hold_remaining
                            shock.duration_steps,  # decay_remaining
                            shock.duration_steps,  # decay_total
                        )
                    )
                logger.info(
                    "Shock at t=%d: assets=%s, magnitude=%.3f, vol_mult=%.1f, duration=%d",
                    timestep,
                    shock.affected_asset_ids,
                    shock.magnitude,
                    shock.volatility_multiplier,
                    shock.duration_steps,
                )

        return multipliers

    def get_volatility_multipliers(self, num_assets: int) -> NDArray[np.float64]:
        """Get current volatility multipliers from active shocks.

        Two-phase schedule per PLAN Part 3, lines 225-226:
        Phase 1 (hold): full volatility_multiplier for duration_steps
        Phase 2 (decay): linearly decay back to 1.0 over duration_steps more

        Args:
            num_assets: Number of assets.

        Returns:
            Array of shape (num_assets,) with volatility multipliers.
        """
        multipliers = np.ones(num_assets, dtype=np.float64)

        for asset_id, effects in self._active_vol_effects.items():
            for vol_mult, hold_remaining, decay_remaining, decay_total in effects:
                if hold_remaining > 0:
                    # Phase 1: hold full multiplier
                    multipliers[asset_id] *= vol_mult
                elif decay_remaining > 0:
                    # Phase 2: linear decay from vol_mult to 1.0
                    decay_fraction = decay_remaining / decay_total
                    current_mult = 1.0 + (vol_mult - 1.0) * decay_fraction
                    multipliers[asset_id] *= current_mult

        return multipliers

    def advance(self) -> None:
        """Advance one timestep, progressing through hold then decay phases."""
        for asset_id in list(self._active_vol_effects.keys()):
            updated: list[tuple[float, int, int, int]] = []
            for (
                vol_mult,
                hold_remaining,
                decay_remaining,
                decay_total,
            ) in self._active_vol_effects[asset_id]:
                if hold_remaining > 0:
                    new_hold = hold_remaining - 1
                    updated.append((vol_mult, new_hold, decay_remaining, decay_total))
                elif decay_remaining > 0:
                    new_decay = decay_remaining - 1
                    if new_decay > 0:
                        updated.append((vol_mult, 0, new_decay, decay_total))
            if updated:
                self._active_vol_effects[asset_id] = updated
            else:
                del self._active_vol_effects[asset_id]

    def reset(self, shocks: list[Shock] | None = None) -> None:
        """Reset the shock manager.

        Args:
            shocks: New list of scheduled shocks, or None to keep existing.
        """
        if shocks is not None:
            self._shocks = list(shocks)
        self._active_vol_effects.clear()


# ===========================================================================
# Fundamental Price Process
# ===========================================================================


class FundamentalPriceProcess:
    """Correlated GBM price process with regime modulation and shocks.

    Generates fundamental prices for all assets using:
    - Geometric Brownian Motion with Ito correction
    - Correlated noise via Cholesky decomposition
    - Regime-dependent drift/volatility/correlation modifiers
    - Shock injection with volatility decay

    The Ito correction (-sigma^2/2) ensures E[S(t+1)] = S(t) * exp(mu*dt).

    Source: PLAN Part 3, lines 182-227
    """

    def __init__(
        self,
        config: MarketConfig,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialize the price process.

        Args:
            config: Market configuration with prices, drifts, volatilities,
                and correlation matrix.
            rng: Random number generator for price noise.
        """
        self._config = config
        self._rng = rng or np.random.default_rng(42)
        self._num_assets = config.num_assets

        # Current fundamental prices
        self._prices = np.array(config.initial_prices, dtype=np.float64)

        # Base parameters
        self._base_drifts = np.array(config.drifts, dtype=np.float64)
        self._base_volatilities = np.array(config.volatilities, dtype=np.float64)

        # Project correlation matrix to ensure PSD
        self._base_correlation = higham_nearest_correlation(config.correlation_matrix)

        # Regime state machine
        self._regime = RegimeStateMachine(
            initial_regime=config.regime.initial,
            transition_matrix=config.regime.transition_probs,
            rng=self._rng,
        )

        # Shock manager
        self._shock_manager = ShockManager(config.shocks)

        # Cholesky factor (recomputed when regime changes correlations)
        self._cholesky: NDArray[np.float64] = self._compute_cholesky(
            self._base_correlation
        )

        # Step counter
        self._timestep: int = 0

    def step(self) -> NDArray[np.float64]:
        """Advance prices by one timestep.

        Applies:
        1. Regime transition
        2. Regime-modified drift, volatility, correlations
        3. Shock price multipliers and volatility effects
        4. Correlated GBM with Ito correction

        Returns:
            Array of new fundamental prices, shape (num_assets,).
        """
        # 1. Regime transition
        self._regime.step()

        # 2. Get regime-modified parameters
        drift_mult = self._regime.get_drift_multiplier()
        vol_mult = self._regime.get_volatility_multiplier()
        modified_corr = self._regime.apply_correlation_modifier(self._base_correlation)

        # Recompute Cholesky for modified correlations
        self._cholesky = self._compute_cholesky(modified_corr)

        # Effective drift and volatility
        drifts = self._base_drifts * drift_mult
        volatilities = self._base_volatilities * vol_mult

        # 3. Apply shock effects
        price_mults = self._shock_manager.get_price_multipliers(
            self._timestep, self._num_assets
        )
        vol_shock_mults = self._shock_manager.get_volatility_multipliers(
            self._num_assets
        )
        volatilities = volatilities * vol_shock_mults

        # Apply shock price multipliers (immediate)
        self._prices = self._prices * price_mults

        # 4. GBM step with Ito correction
        # S(t+1) = S(t) * exp((mu - sigma^2/2)*dt + sigma*sqrt(dt)*Z)
        # Source: PLAN Part 3, line 184
        dt = GBM_DT
        epsilon = self._rng.standard_normal(self._num_assets)
        correlated_noise = self._cholesky @ epsilon  # Z = L * epsilon

        log_returns = (drifts - 0.5 * volatilities**2) * dt + volatilities * np.sqrt(
            dt
        ) * correlated_noise
        self._prices = self._prices * np.exp(log_returns)

        # Advance shock decay
        self._shock_manager.advance()
        self._timestep += 1

        return self._prices.copy()

    def get_prices(self) -> NDArray[np.float64]:
        """Return current fundamental prices.

        Returns:
            Copy of current prices, shape (num_assets,).
        """
        return self._prices.copy()

    def get_regime(self) -> Regime:
        """Return the current regime.

        Returns:
            Current Regime enum value.
        """
        return self._regime.current_regime

    def get_timestep(self) -> int:
        """Return the current timestep.

        Returns:
            Current step number.
        """
        return self._timestep

    def reset(self, shocks: list[Shock] | None = None) -> None:
        """Reset the price process to initial state.

        Args:
            shocks: Optional new shock schedule for next episode.
        """
        self._prices = np.array(self._config.initial_prices, dtype=np.float64)
        self._regime.reset(self._config.regime.initial)
        self._shock_manager.reset(shocks)
        self._cholesky = self._compute_cholesky(self._base_correlation)
        self._timestep = 0

    def _compute_cholesky(self, corr_matrix: CorrelationMatrix) -> NDArray[np.float64]:
        """Compute the Cholesky decomposition of a correlation matrix.

        Falls back to Higham projection if the matrix is not PSD.

        Args:
            corr_matrix: A correlation matrix.

        Returns:
            Lower triangular Cholesky factor L such that L @ L.T = corr.
        """
        try:
            return np.asarray(np.linalg.cholesky(corr_matrix), dtype=np.float64)
        except np.linalg.LinAlgError:
            logger.warning("Correlation matrix not PSD, applying Higham projection")
            projected = higham_nearest_correlation(corr_matrix)
            try:
                return np.asarray(np.linalg.cholesky(projected), dtype=np.float64)
            except np.linalg.LinAlgError:
                logger.error(
                    "Cholesky failed after Higham projection; "
                    "falling back to identity matrix"
                )
                return np.eye(corr_matrix.shape[0], dtype=np.float64)
