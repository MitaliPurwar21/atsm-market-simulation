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
    HIGHAM_EPSILON,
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
            self.base_corr = correlation_matrix.to(
                device=self.device, dtype=torch.float32,
            )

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

        self.step_count: int = 0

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
        """Compute Cholesky with fallback to identity on failure.

        Args:
            corr: (num_assets, num_assets) correlation matrix.

        Returns:
            (num_assets, num_assets) lower-triangular Cholesky factor.
        """
        # Add small epsilon for strict PSD (matches CPU higham)
        corr = corr + HIGHAM_EPSILON * torch.eye(
            self.num_assets, device=self.device, dtype=torch.float32,
        )
        # Re-normalize diagonal
        d = torch.sqrt(torch.diag(corr))
        corr = corr / torch.outer(d, d)

        try:
            return torch.linalg.cholesky(corr)
        except torch._C._LinAlgError:
            logger.warning("Cholesky failed, using identity")
            return torch.eye(
                self.num_assets, device=self.device, dtype=torch.float32,
            )

    def _update_cholesky_all(self) -> None:
        """Recompute Cholesky factors for all envs based on current regimes."""
        # Group envs by regime to avoid redundant Cholesky computations
        for regime_idx in range(3):
            mask = self.regimes == regime_idx
            if not mask.any():
                continue
            corr = self._apply_regime_correlation(regime_idx)
            chol = self._safe_cholesky(corr)
            self.cholesky[mask] = chol.unsqueeze(0)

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
