"""Batched GPU price process with per-env regime switching and shocks.

Replicates FundamentalPriceProcess.step() exactly as tensor operations:
- Geometric Brownian Motion with Ito correction
- Correlated noise via batched Cholesky decomposition
- Per-env independent Markov regime transitions (BULL/BEAR/CRISIS)
- Shock injection with hold + linear decay phases

Reference: atsm/envs/price_process.py (CPU version)
"""

from __future__ import annotations

import logging
import math

import torch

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
from atsm.core.types import Shock

logger = logging.getLogger(__name__)

# Regime indices
BULL: int = 0
BEAR: int = 1
CRISIS: int = 2


def _higham_nearest_correlation_torch(
    raw_matrix: torch.Tensor,
    max_iterations: int = HIGHAM_MAX_ITERATIONS,
    tol: float = HIGHAM_CONVERGENCE_TOL,
    epsilon: float = HIGHAM_EPSILON,
) -> torch.Tensor:
    """GPU port of ``atsm.envs.price_process.higham_nearest_correlation``.

    Alternating projections (Higham 2002) between the PSD cone and the
    unit-diagonal set with Dykstra's correction. Must match the CPU
    reference numerically; see tests/unit for parity checks.
    """
    n = raw_matrix.shape[0]
    device = raw_matrix.device
    orig_dtype = raw_matrix.dtype
    # Higham is numerically sensitive — run in float64 then cast back.
    # Pass device explicitly so a CPU tensor input still produces a
    # device-consistent computation (eye_n below lives on `device`).
    X = raw_matrix.to(device=device, dtype=torch.float64).clone()
    Y = X.clone()
    delta_S = torch.zeros_like(X)
    eye_n = torch.eye(n, device=device, dtype=torch.float64)

    for _ in range(max_iterations):
        # Dykstra's correction
        R = X - delta_S

        # Project onto PSD cone: zero out negative eigenvalues.
        eigenvalues, eigenvectors = torch.linalg.eigh(R)
        eigenvalues = torch.clamp(eigenvalues, min=0.0)
        X_new = (eigenvectors * eigenvalues.unsqueeze(-2)) @ eigenvectors.transpose(-1, -2)

        delta_S = X_new - R

        # Project onto unit-diagonal set.
        Y_prev = Y
        Y = X_new.clone()
        Y.diagonal().fill_(1.0)

        # Frobenius-norm convergence check.
        if torch.linalg.norm(Y - Y_prev) < tol:
            break

        X = Y.clone()

    # Strict PD: nudge the diagonal, then renormalize to unit diagonal.
    result = Y + epsilon * eye_n
    d = torch.sqrt(torch.diag(result))
    result = result / torch.outer(d, d)
    return result.to(dtype=orig_dtype)


class VectorizedPriceProcess:
    """Batched GBM price process for parallel market simulation.

    Each of batch_size environments has independent regime state,
    Cholesky factor, and price paths. Correlated noise across assets
    within each environment.

    Args:
        batch_size: Number of parallel environments.
        num_assets: Number of correlated assets.
        drifts: Per-asset base drift rates.
        volatilities: Per-asset base volatility rates.
        correlation_matrix: (num_assets, num_assets) base correlation.
            If None, uses identity (uncorrelated).
        transition_matrix: (3, 3) Markov regime transition probabilities.
            If None, uses default from the master plan.
        shocks: Pre-scheduled shock events (shared across envs since
            all envs run the same teacher config).
        device: Torch device.
        seed: Random seed.
    """

    def __init__(
        self,
        batch_size: int,
        num_assets: int,
        drifts: list[float],
        volatilities: list[float],
        correlation_matrix: torch.Tensor | None = None,
        transition_matrix: torch.Tensor | None = None,
        shocks: list[Shock] | None = None,
        device: torch.device | None = None,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.num_assets = num_assets
        self.device = device or torch.device("cpu")
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(seed)

        # Base parameters (constant across envs)
        self.base_drifts = torch.tensor(
            drifts, device=self.device, dtype=torch.float32,
        )
        self.base_vols = torch.tensor(
            volatilities, device=self.device, dtype=torch.float32,
        )

        if correlation_matrix is None:
            self.base_corr = torch.eye(
                num_assets, device=self.device, dtype=torch.float32,
            )
        else:
            # Match CPU FundamentalPriceProcess.__init__: project the
            # user-supplied correlation matrix to the nearest valid PSD
            # correlation once at init so downstream code always works
            # with a well-formed matrix.
            raw = correlation_matrix.to(
                device=self.device, dtype=torch.float32,
            )
            self.base_corr = _higham_nearest_correlation_torch(raw)

        # Default transition matrix from master plan (matches CPU RegimeStateMachine)
        if transition_matrix is None:
            self.transition_matrix = torch.tensor(
                [
                    [0.998, 0.0015, 0.0005],
                    [0.002, 0.997, 0.001],
                    [0.001, 0.004, 0.995],
                ],
                device=self.device, dtype=torch.float32,
            )
        else:
            self.transition_matrix = transition_matrix.to(
                device=self.device, dtype=torch.float32,
            )

        # Regime multiplier lookup tables
        self._drift_mult_table = torch.tensor(
            REGIME_DRIFT_MULTIPLIER, device=self.device, dtype=torch.float32,
        )
        self._vol_mult_table = torch.tensor(
            REGIME_VOLATILITY_MULTIPLIER, device=self.device, dtype=torch.float32,
        )
        self._corr_mult_table = torch.tensor(
            REGIME_CORRELATION_MULTIPLIER, device=self.device, dtype=torch.float32,
        )

        # Shock schedule (shared across all envs)
        self._shocks = list(shocks) if shocks else []

        # --- Per-env state (initialized in reset) ---
        self.prices = torch.zeros(
            batch_size, num_assets, device=self.device, dtype=torch.float32,
        )
        self.prev_prices = torch.zeros_like(self.prices)
        self.regimes = torch.zeros(
            batch_size, device=self.device, dtype=torch.long,
        )
        self.cholesky = torch.zeros(
            batch_size, num_assets, num_assets,
            device=self.device, dtype=torch.float32,
        )

        # Shock volatility effects: (batch_size, num_assets) current multiplier
        # Simplified from CPU's per-asset list of (vol_mult, hold, decay, total)
        # to fixed-size tensors for GPU compatibility.
        self._shock_vol_mult = torch.ones(
            num_assets, device=self.device, dtype=torch.float32,
        )
        self._shock_hold_remaining = torch.zeros(
            num_assets, device=self.device, dtype=torch.long,
        )
        self._shock_decay_remaining = torch.zeros(
            num_assets, device=self.device, dtype=torch.long,
        )
        self._shock_decay_total = torch.zeros(
            num_assets, device=self.device, dtype=torch.long,
        )
        self._shock_base_mult = torch.ones(
            num_assets, device=self.device, dtype=torch.float32,
        )

        # Per-regime Cholesky factor cache. BEAR/CRISIS regime-modified
        # correlation matrices are deterministically non-PSD by design
        # (1.2x off-diagonal for BEAR, 0.9 floor for CRISIS), which forced
        # the O(n^3) iterative Higham projection inside _safe_cholesky to
        # run every time any env transitioned regimes. On batch=512 that
        # meant several Higham iterations per step — job 6473809 spent its
        # full 1h50m walltime in this loop with zero outer iterations
        # completed. Pre-computing once and indexing on step is ~10000x
        # cheaper.
        self._regime_cholesky_cache = torch.zeros(
            3, num_assets, num_assets,
            device=self.device, dtype=torch.float32,
        )
        self._precompute_regime_cholesky()

        self.step_count: int = 0

    # ------------------------------------------------------------------
    # Reconfigure (in-place; keeps all GPU buffers allocated)
    # ------------------------------------------------------------------

    def reconfigure(
        self,
        drifts: list[float],
        volatilities: list[float],
        correlation_matrix: torch.Tensor | None = None,
        shocks: list[Shock] | None = None,
        seed: int | None = None,
    ) -> None:
        """Update base parameters in-place without reallocating buffers.

        Preserves batch_size, num_assets, transition_matrix, regime lookup
        tables, and all per-env state tensors (prices/regimes/cholesky/
        shock state). Caller is expected to call ``reset()`` after this.
        """
        if len(drifts) != self.num_assets:
            raise ValueError(
                f"drifts length {len(drifts)} != num_assets {self.num_assets}"
            )
        if len(volatilities) != self.num_assets:
            raise ValueError(
                f"volatilities length {len(volatilities)} != num_assets "
                f"{self.num_assets}"
            )

        new_drifts = torch.as_tensor(
            drifts, device=self.device, dtype=torch.float32,
        )
        new_vols = torch.as_tensor(
            volatilities, device=self.device, dtype=torch.float32,
        )
        self.base_drifts.copy_(new_drifts)
        self.base_vols.copy_(new_vols)

        if correlation_matrix is None:
            self.base_corr.copy_(
                torch.eye(
                    self.num_assets, device=self.device, dtype=torch.float32,
                )
            )
        else:
            raw = correlation_matrix.to(
                device=self.device, dtype=torch.float32,
            )
            projected = _higham_nearest_correlation_torch(raw)
            self.base_corr.copy_(projected)

        self._shocks = list(shocks) if shocks else []
        if seed is not None:
            self._gen.manual_seed(seed)

        # base_corr changed above — cached regime Cholesky factors are
        # now stale and must be rebuilt before the next step().
        self._precompute_regime_cholesky()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self,
        initial_prices: torch.Tensor,
        initial_regime: int = BULL,
    ) -> None:
        """Reset price process for a new episode.

        Args:
            initial_prices: (batch_size, num_assets) starting prices.
            initial_regime: Starting regime index (0=BULL, 1=BEAR, 2=CRISIS).
        """
        self.prices.copy_(initial_prices)
        self.prev_prices.copy_(initial_prices)
        self.regimes.fill_(initial_regime)
        self._update_cholesky_all()
        self._shock_vol_mult.fill_(1.0)
        self._shock_hold_remaining.zero_()
        self._shock_decay_remaining.zero_()
        self._shock_decay_total.zero_()
        self._shock_base_mult.fill_(1.0)
        self.step_count = 0

    # ------------------------------------------------------------------
    # Cholesky computation
    # ------------------------------------------------------------------

    def _apply_regime_correlation(
        self, regime: int,
    ) -> torch.Tensor:
        """Apply regime-dependent correlation modification.

        Matches CPU RegimeStateMachine.apply_correlation_modifier() exactly:
        - BULL: base correlations unchanged
        - BEAR: 1.2x off-diagonal correlations
        - CRISIS: all off-diagonal correlations forced to >= 0.9

        Args:
            regime: Regime index (0/1/2).

        Returns:
            (num_assets, num_assets) modified correlation matrix.
        """
        n = self.num_assets
        corr = self.base_corr.clone()

        if regime == CRISIS:
            # Force all off-diagonal correlations >= 0.9
            mask = ~torch.eye(n, device=self.device, dtype=torch.bool)
            corr[mask] = torch.clamp(corr[mask], min=CRISIS_CORRELATION_FLOOR)
        else:
            # Multiply off-diagonal by regime factor
            mult = self._corr_mult_table[regime].item()
            mask = ~torch.eye(n, device=self.device, dtype=torch.bool)
            corr[mask] = torch.clamp(corr[mask] * mult, min=-1.0, max=1.0)

        # Ensure diagonal is 1.0
        corr.fill_diagonal_(1.0)
        return corr

    def _safe_cholesky(self, corr: torch.Tensor) -> torch.Tensor:
        """Compute Cholesky, projecting via Higham if the matrix is not PSD.

        Mirrors the 3-tier fallback in the CPU reference
        ``atsm.envs.price_process.FundamentalPriceProcess._compute_cholesky``:

        1. Direct ``torch.linalg.cholesky``.
        2. On failure, project onto the nearest valid correlation matrix
           (Higham 2002) and retry.
        3. Only if step 2 still fails, fall back to identity with an
           ERROR log — this path should never be hit for realistic inputs.

        The previous GPU implementation skipped step 2 entirely and always
        fell through to identity, silently replacing the correlated price
        process with uncorrelated unit-variance noise.

        Args:
            corr: (num_assets, num_assets) correlation matrix.

        Returns:
            (num_assets, num_assets) lower-triangular Cholesky factor.
        """
        try:
            return torch.linalg.cholesky(corr)
        except torch._C._LinAlgError:
            logger.warning(
                "Correlation matrix not PSD, applying Higham projection",
            )
            projected = _higham_nearest_correlation_torch(corr)
            try:
                return torch.linalg.cholesky(projected)
            except torch._C._LinAlgError:
                logger.error(
                    "Cholesky failed after Higham projection; "
                    "falling back to identity matrix",
                )
                return torch.eye(
                    self.num_assets,
                    device=self.device,
                    dtype=torch.float32,
                )

    def _precompute_regime_cholesky(self) -> None:
        """Fill _regime_cholesky_cache with Cholesky factors for all 3 regimes.

        Invoked once at __init__ and again from reconfigure() when
        base_corr changes. Each regime's correlation matrix is a pure
        function of base_corr + the fixed multiplier/floor tables, so
        three Cholesky calls here replace the 3 * (calls-per-step)
        Cholesky calls the old _update_cholesky_all path performed.
        Expensive Higham projection (BEAR/CRISIS are non-PSD by design)
        runs at most three times per reconfigure instead of per step.
        """
        for regime_idx in range(3):
            corr = self._apply_regime_correlation(regime_idx)
            chol = self._safe_cholesky(corr)
            self._regime_cholesky_cache[regime_idx].copy_(chol)

    def _update_cholesky_all(self) -> None:
        """Gather per-env Cholesky factors from the regime cache.

        Old implementation called Cholesky+Higham inside the hot step()
        path whenever any env transitioned regimes. Job 6473809 spent
        its full 1h50m walltime in that loop and completed zero outer
        iterations. Fancy-indexing the (3, A, A) cache by a (B,) regime
        tensor returns a (B, A, A) view with identical semantics.
        """
        self.cholesky.copy_(self._regime_cholesky_cache[self.regimes])

    # ------------------------------------------------------------------
    # Shock handling
    # ------------------------------------------------------------------

    def _process_shocks(self) -> torch.Tensor:
        """Process shock price multipliers and start new volatility effects.

        Returns:
            (num_assets,) price multipliers for this timestep.
        """
        price_mults = torch.ones(
            self.num_assets, device=self.device, dtype=torch.float32,
        )

        for shock in self._shocks:
            if shock.timestep == self.step_count:
                for asset_id in shock.affected_asset_ids:
                    price_mults[asset_id] *= 1.0 + shock.magnitude
                    # Start volatility effect
                    self._shock_base_mult[asset_id] = shock.volatility_multiplier
                    self._shock_hold_remaining[asset_id] = shock.duration_steps
                    self._shock_decay_remaining[asset_id] = shock.duration_steps
                    self._shock_decay_total[asset_id] = shock.duration_steps

        return price_mults

    def _get_vol_shock_multipliers(self) -> torch.Tensor:
        """Get current volatility multipliers from active shocks.

        Two-phase schedule (matches CPU ShockManager exactly):
        Phase 1 (hold): full multiplier for hold_remaining steps
        Phase 2 (decay): linearly decay from vol_mult to 1.0

        Returns:
            (num_assets,) volatility multipliers.
        """
        mults = torch.ones(
            self.num_assets, device=self.device, dtype=torch.float32,
        )

        in_hold = self._shock_hold_remaining > 0
        in_decay = (~in_hold) & (self._shock_decay_remaining > 0)

        # Phase 1: full multiplier
        mults[in_hold] = self._shock_base_mult[in_hold]

        # Phase 2: linear decay
        if in_decay.any():
            decay_frac = (
                self._shock_decay_remaining[in_decay].float()
                / self._shock_decay_total[in_decay].float().clamp(min=1)
            )
            mults[in_decay] = 1.0 + (self._shock_base_mult[in_decay] - 1.0) * decay_frac

        return mults

    def _advance_shocks(self) -> None:
        """Advance shock hold/decay counters by one step."""
        # Decrement hold first
        in_hold = self._shock_hold_remaining > 0
        self._shock_hold_remaining[in_hold] -= 1

        # Then decrement decay for those not in hold
        not_in_hold = self._shock_hold_remaining == 0
        in_decay = not_in_hold & (self._shock_decay_remaining > 0)
        self._shock_decay_remaining[in_decay] -= 1

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self) -> None:
        """Advance prices by one timestep for all environments.

        Replicates FundamentalPriceProcess.step() exactly:
        1. Per-env regime transition (independent Markov chains)
        2. Regime-modified drift, volatility, correlations
        3. Shock price multipliers and volatility effects
        4. Correlated GBM with Ito correction
        5. Advance shock decay
        """
        self.prev_prices.copy_(self.prices)

        # 1. Per-env regime transitions
        probs = self.transition_matrix[self.regimes]  # (B, 3)
        new_regimes = torch.multinomial(
            probs, 1, generator=self._gen,
        ).squeeze(-1)
        regime_changed = new_regimes != self.regimes
        self.regimes = new_regimes

        # Recompute Cholesky only if any regime changed
        if regime_changed.any():
            self._update_cholesky_all()

        # 2. Regime-modified parameters
        drift_mult = self._drift_mult_table[self.regimes]  # (B,)
        vol_mult = self._vol_mult_table[self.regimes]       # (B,)

        eff_drift = self.base_drifts.unsqueeze(0) * drift_mult.unsqueeze(1)  # (B, A)
        eff_vol = self.base_vols.unsqueeze(0) * vol_mult.unsqueeze(1)         # (B, A)

        # 3. Shock effects
        price_mults = self._process_shocks()  # (A,)
        vol_shock_mults = self._get_vol_shock_multipliers()  # (A,)
        eff_vol = eff_vol * vol_shock_mults.unsqueeze(0)  # broadcast (B, A)

        # Apply shock price multipliers (immediate, shared across envs)
        self.prices = self.prices * price_mults.unsqueeze(0)

        # 4. Correlated GBM with Ito correction
        # S(t+1) = S(t) * exp((mu - sigma^2/2)*dt + sigma*sqrt(dt)*Z)
        dt = GBM_DT
        epsilon = torch.randn(
            self.batch_size, self.num_assets, 1,
            device=self.device, generator=self._gen,
        )
        z = (self.cholesky @ epsilon).squeeze(-1)  # (B, A)

        log_returns = (
            (eff_drift - 0.5 * eff_vol ** 2) * dt
            + eff_vol * math.sqrt(dt) * z
        )
        self.prices = self.prices * torch.exp(log_returns)

        # 5. Advance shock decay
        self._advance_shocks()
        self.step_count += 1

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_price_change(self) -> torch.Tensor:
        """Get price change from previous step.

        Returns:
            (batch_size, num_assets) price deltas.
        """
        return self.prices - self.prev_prices
