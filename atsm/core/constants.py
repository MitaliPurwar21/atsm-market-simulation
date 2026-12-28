"""All magic numbers with documented sources for the ATSM framework.

Every numeric constant used in algorithms, formulas, or environment logic
lives here. Configuration defaults (configurable per-experiment) live in
types.py dataclasses instead. This module holds values that are fixed by
the mathematics or the research design.

Source abbreviations:
    PLAN = ATSM-MASTER-PLAN.txt
    A-S  = Avellaneda & Stoikov (2008)
    M-S  = Moody & Saffell (2001) — Differential Sharpe Ratio
    HIG  = Higham (2002) — Nearest Correlation Matrix
    GBM  = Geometric Brownian Motion (standard Ito calculus)
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

# ===========================================================================
# Order Book
# ===========================================================================

# Number of resting bid/ask levels placed at reset for initial liquidity.
# Source: PLAN Part 3, lines 162-164
ORDERBOOK_SEED_LEVELS: int = 10
ORDERBOOK_SEED_QUANTITY: int = 10

# System agent ID used for seed orders (not a real agent).
# Source: PLAN Part 3, line 165
SYSTEM_AGENT_ID: int = -1

# ===========================================================================
# Price Process (GBM + Ito)
# ===========================================================================

# Discrete time step for GBM simulation.
# Each step represents one abstract trading period. With volatility ~0.002
# per step and sqrt(252) annualization, this is calibrated to daily-scale
# dynamics. episode_length=2500 thus spans ~10 trading years, giving the
# student multiple regime cycles (bull/bear/crisis) to learn from.
# Source: PLAN Part 3, line 183; standard GBM discretization
GBM_DT: float = 1.0

# Higham (2002) alternating projections for nearest correlation matrix.
# Source: HIG; PLAN Part 3, lines 197-202
HIGHAM_MAX_ITERATIONS: int = 100  # conservative upper bound (typically 5-10)
HIGHAM_EPSILON: float = 1e-6  # diagonal perturbation for strict PSD
HIGHAM_CONVERGENCE_TOL: float = 1e-8  # convergence tolerance for iterations

# ===========================================================================
# Regime State Machine Modifiers
# ===========================================================================
# Applied multiplicatively to base drift, volatility, and correlations.
# Source: PLAN Part 3, lines 207-210

# Drift modifiers indexed by Regime enum (BULL=0, BEAR=1, CRISIS=2)
REGIME_DRIFT_MULTIPLIER: NDArray[np.float64] = np.array(
    [1.5, -1.0, -2.0], dtype=np.float64
)

# Volatility modifiers — explicitly set, not additive.
# "Volatility is set explicitly in all three branches" (PLAN Part 3, line 212)
REGIME_VOLATILITY_MULTIPLIER: NDArray[np.float64] = np.array(
    [0.8, 1.5, 3.0], dtype=np.float64
)

# Correlation modifiers:
#   BULL: base correlations unchanged (1.0x)
#   BEAR: 1.2x base correlations
#   CRISIS: all correlations forced to 0.9+
# Source: PLAN Part 3, lines 207-210
REGIME_CORRELATION_MULTIPLIER: NDArray[np.float64] = np.array(
    [1.0, 1.2, 1.0], dtype=np.float64  # CRISIS handled specially, not via multiplier
)
CRISIS_CORRELATION_FLOOR: float = 0.9  # all pairs forced >= this in CRISIS

# ===========================================================================
# Differential Sharpe Ratio (DSR)
# ===========================================================================
# Reference: Moody & Saffell (2001); PLAN Part 5, lines 463-472

DSR_ETA: float = 0.01  # EMA smoothing coefficient for A_t and B_t
DSR_A0: float = 0.0  # initial EMA of returns
DSR_B0: float = 1e-6  # initial EMA of squared returns (avoid div-by-zero)
DSR_DENOMINATOR_CLAMP: float = 1e-8  # if (B - A^2) < this, DSR = 0

# ===========================================================================
# Student Reward Components
# ===========================================================================
# Source: PLAN Part 5, lines 475-483

TURNOVER_PENALTY_LAMBDA: float = 0.001  # L1 weight change penalty
DRAWDOWN_THRESHOLD: float = 0.08  # 8% drawdown before penalty activates
DRAWDOWN_PENALTY_LAMBDA: float = 0.5  # quadratic penalty weight
# Penalty = lambda * max(0, drawdown - threshold)^2
# 15% drawdown penalized ~12.25x more than 10%: (0.07/0.02)^2 = 12.25

# ===========================================================================
# Portfolio Constraints (iterative clamp-and-rescale)
# ===========================================================================
# Source: PLAN Part 5, lines 432-446

MAX_SINGLE_ASSET_WEIGHT: float = 0.30  # per-stock diversification cap
MIN_CASH_WEIGHT: float = 0.05  # liquidity buffer
MIN_WEIGHT: float = 1e-6  # numerical floor (no true zero weights)
CONSTRAINT_MAX_ITERATIONS: int = 10  # max projection iterations
CONSTRAINT_CONVERGENCE_TOL: float = 1e-10  # |sum(w) - 1.0| tolerance

# ===========================================================================
# Order Translation (weights -> orders)
# ===========================================================================
# Source: PLAN Part 5, lines 456-458

MIN_TRADE_FRACTION: float = 0.005  # 0.5% of portfolio value; avoids micro-rebalancing

# Limit of the student's orders relative to the mid price.
STUDENT_MAX_SLIPPAGE: float = 0.002

# ===========================================================================
# Imitation Pre-Training (Behavioral Cloning)
# ===========================================================================
# Source: PLAN Part 5, lines 487-496

EXPERT_RISK_PARITY_WEIGHT: float = 0.6  # blend weight for risk-parity
EXPERT_MOMENTUM_WEIGHT: float = 0.4  # blend weight for momentum
EXPERT_CASH_OVERRIDE: float = 0.20  # cash allocation when stress detected
EXPERT_STRESS_VOL_MULTIPLIER: float = (
    2.0  # max(sigma) > 2*median(sigma) triggers override
)

# ===========================================================================
# Teacher Action Space Scaling
# ===========================================================================
# Source: PLAN Part 6, lines 540-544
# Maps raw Gaussian output in [-1, 1] to valid parameter ranges.

# Aggressiveness: (x+1)/2 * 1.9 + 0.1 -> [0.1, 2.0]
AGGRESSIVENESS_MIN: float = 0.1
AGGRESSIVENESS_MAX: float = 2.0

# Fee rate: (x+1)/2 * 0.0049 + 0.0001 -> [0.0001, 0.005]
FEE_RATE_MIN: float = 0.0001
FEE_RATE_MAX: float = 0.005

# Shock magnitude: (x+1)/2 * 0.19 + 0.01 -> [0.01, 0.20]
SHOCK_MAGNITUDE_MIN: float = 0.01
SHOCK_MAGNITUDE_MAX: float = 0.20

# Volatility scale: (x+1)/2 * 2.9 + 0.1 -> [0.1, 3.0]
VOLATILITY_SCALE_MIN: float = 0.1
VOLATILITY_SCALE_MAX: float = 3.0

# Minimum population constraints
# Source: PLAN Part 6, lines 555-556
MIN_TOTAL_AGENTS: int = 3
MIN_MARKET_MAKERS: int = 5  # one per asset

# ===========================================================================
# Teacher Reward — Zone of Proximal Development
# ===========================================================================
# Source: PLAN Part 6, lines 559-612

ZPD_IMPROVEMENT_WEIGHT: float = 0.5
ZPD_DIFFICULTY_WEIGHT: float = 0.3
ZPD_DIVERSITY_WEIGHT: float = 0.2

ZPD_TARGET_BASE: float = 0.3  # initial difficulty target Sharpe
ZPD_TARGET_SLOPE: float = 0.3  # target = base + slope * training_progress
ZPD_SIGMA: float = 0.3  # Gaussian width for difficulty signal

ZPD_DIVERSITY_WINDOW: int = 20  # compare against last N configs
ZPD_BURN_IN_ITERATIONS: int = 50  # no teacher backprop for first N iterations

# Reward normalization (Welford's online algorithm)
# Source: PLAN Part 6, line 596
REWARD_NORMALIZATION_CLAMP: float = 1e-8  # floor for sqrt(running_var)

# Collapse detection
# Source: PLAN Part 6, lines 605-607
COLLAPSE_ENTROPY_THRESHOLD: float = 0.5  # Shannon entropy floor
COLLAPSE_PATIENCE: int = 100  # consecutive iterations before intervention
COLLAPSE_ENTROPY_MULTIPLIER: float = 2.0  # increase entropy_coeff by this factor

# ===========================================================================
# Curriculum Warm-up
# ===========================================================================
# Source: PLAN Part 6, lines 636-641

WARMUP_SHARPE_THRESHOLD: float = 0.2  # student Sharpe to exit burn-in
BLEND_INITIAL_RATIO: float = 0.0  # start with easy config only
BLEND_INCREMENT: float = 0.05  # per-episode increase toward full teacher control

# ===========================================================================
# Evaluation & Annualization
# ===========================================================================
# Source: PLAN Part 9, lines 738-820

# Annualize per-step Sharpe: multiply by sqrt(steps_per_year).
# With GBM_DT=1.0 calibrated to daily scale, 252 steps = 1 trading year.
ANNUALIZATION_FACTOR: float = math.sqrt(252)
RISK_FREE_RATE: float = 0.0  # zero in simulation; document in paper
SORTINO_MAR: float = 0.0  # Minimum Acceptable Return for Sortino

# Statistical testing
# Source: PLAN Part 9, lines 818-820
SIGNIFICANCE_LEVEL: float = 0.05  # p-value threshold
BOOTSTRAP_RESAMPLES: int = 1000  # for confidence intervals
COHENS_D_LARGE: float = 0.8  # effect size threshold

# Evaluation seeds
# Source: PLAN Part 9, line 811
EVAL_SEEDS: list[int] = [42, 123, 456, 789, 1024]

# ===========================================================================
# Zoo Agent Convergence Criteria
# ===========================================================================
# Source: PLAN Part 4, lines 344-378
# Evaluated every zoo_eval_interval steps over a rolling window.

# Market Maker RL convergence
# Source: PLAN Part 4, lines 349-351
MM_CONVERGENCE_INVENTORY_RATIO: float = 0.5  # mean|inventory| < 0.5 * max_inventory
MM_CONVERGENCE_FILL_RATE: float = 0.30  # fill rate > 30%

# Momentum RL convergence
# Source: PLAN Part 4, lines 353-354
MOMENTUM_FREQ_LOWER: float = 0.5  # trade freq >= 0.5x of rule-based
MOMENTUM_FREQ_UPPER: float = 2.0  # trade freq <= 2.0x of rule-based

# Mean Reversion RL convergence
# Source: PLAN Part 4, line 359
MEAN_REVERSION_MAX_HOLD_STEPS: int = 200  # avg hold time < 200 steps

# Manipulator RL convergence
# Source: PLAN Part 4, line 364
MANIPULATOR_MIN_CANCEL_RATE: float = 0.40  # cancel rate > 40%

# Institutional RL convergence
# Source: PLAN Part 4, line 368
INSTITUTIONAL_MIN_COMPLETION: float = 0.80  # complete > 80% of target

# ===========================================================================
# Opponent Modeling Features
# ===========================================================================
# Source: PLAN Part 4, lines 325-329

OPPONENT_ROLLING_WINDOW: int = 10  # steps for order flow, cancel rate, etc.

# ===========================================================================
# Market Impact (Real Data Replay)
# ===========================================================================
# price_impact = IMPACT_LAMBDA * sigma_daily * sqrt(v_student / V_daily)
# Source: Toth et al. (2011), Almgren et al. (2005); PLAN Part 7, line 678

IMPACT_LAMBDA: float = 0.1  # market impact coefficient (calibrate from data)

# ===========================================================================
# Real Data Validation
# ===========================================================================
# Source: PLAN Part 11, lines 894-900; Part 14, lines 1106-1126

ZERO_SHOT_EVAL_EPISODES: int = 100  # episodes for zero-shot transfer test
FINE_TUNE_STEPS: int = 10_000  # additional PPO steps on real data
KS_SIGNIFICANCE_THRESHOLD: float = 0.01  # KS test p-value for divergence flag

# ===========================================================================
# PPO Algorithm Constants (non-configurable)
# ===========================================================================
# Source: PLAN Part 16, line 1244

ADAM_EPSILON: float = 1e-5  # Adam optimizer epsilon
