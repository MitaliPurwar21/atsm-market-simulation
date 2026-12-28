"""All dataclasses, enums, and type aliases for the ATSM framework.

This module is the single source of truth for every data structure used across
the project. Nothing else defines types — import from here.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

OrderID = int
AgentID = int
AssetID = int
Timestamp = int
Portfolio = dict[AssetID, float]
PortfolioWeights = NDArray[np.float64]  # shape (num_assets + 1,) including cash
CorrelationMatrix = NDArray[np.float64]  # shape (num_assets, num_assets)
TransitionMatrix = NDArray[np.float64]  # shape (3, 3) for 3 regimes


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Regime(enum.IntEnum):
    """Market regime states for the Markov chain."""

    BULL = 0
    BEAR = 1
    CRISIS = 2


class OrderType(enum.Enum):
    """Supported order types for the continuous double auction."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"
    IOC = "IOC"  # Immediate-Or-Cancel
    CANCEL = "CANCEL"


class OrderSide(enum.Enum):
    """Order direction."""

    BUY = "BUY"
    SELL = "SELL"


class AgentType(enum.Enum):
    """Zoo agent types."""

    MARKET_MAKER = "market_maker"
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    MANIPULATOR = "manipulator"
    NOISE = "noise"
    INSTITUTIONAL = "institutional"


class TeacherType(enum.Enum):
    """Teacher algorithm variants."""

    PPO = "ppo"
    BAYESIAN = "bayesian"
    RANDOM = "random"
    NONE = "none"


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------


@dataclass
class Order:
    """A single order submitted to the order book.

    Attributes:
        order_id: Unique identifier for this order.
        agent_id: ID of the agent that submitted this order.
        asset_id: Index of the asset (0 to num_assets - 1).
        order_type: Type of order (LIMIT, MARKET, IOC, CANCEL).
        side: Buy or sell direction.
        price: Limit price (rounded to tick_size at submission).
        quantity: Requested order size in shares.
        timestamp: Step number when submitted.
    """

    order_id: OrderID
    agent_id: AgentID
    asset_id: AssetID
    order_type: OrderType
    side: OrderSide
    price: float
    quantity: float
    timestamp: Timestamp


@dataclass
class Trade:
    """A matched trade produced by the order book.

    Attributes:
        trade_id: Unique identifier for this trade.
        asset_id: Index of the asset traded.
        price: Execution price.
        quantity: Number of shares traded.
        buyer_agent_id: Agent ID of the buyer.
        seller_agent_id: Agent ID of the seller.
        buyer_order_id: Order ID of the buy side.
        seller_order_id: Order ID of the sell side.
        fee: Transaction fee charged for this trade.
        timestamp: Step number when trade was executed.
    """

    trade_id: int
    asset_id: AssetID
    price: float
    quantity: float
    buyer_agent_id: AgentID
    seller_agent_id: AgentID
    buyer_order_id: OrderID
    seller_order_id: OrderID
    fee: float
    timestamp: Timestamp


@dataclass
class Shock:
    """A price shock event injected into the market.

    Attributes:
        timestep: Step at which the shock fires.
        affected_asset_ids: Which assets are impacted.
        magnitude: Fractional price change (e.g., -0.15 for -15%).
        volatility_multiplier: Multiplier applied to volatility.
        duration_steps: How many steps the volatility effect lasts.
    """

    timestep: Timestamp
    affected_asset_ids: list[AssetID]
    magnitude: float
    volatility_multiplier: float
    duration_steps: int


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RegimeConfig:
    """Regime state machine configuration.

    Attributes:
        initial: Starting regime.
        transition_probs: 3x3 Markov transition matrix indexed by Regime.
    """

    initial: Regime = Regime.BULL
    transition_probs: TransitionMatrix = field(
        default_factory=lambda: np.array(
            [
                [0.998, 0.0015, 0.0005],  # BULL ->
                [0.002, 0.997, 0.001],  # BEAR ->
                [0.001, 0.004, 0.995],  # CRISIS ->
            ],
            dtype=np.float64,
        )
    )


@dataclass
class MarketConfig:
    """Full market environment configuration.

    Attributes:
        num_assets: Number of tradeable assets (excluding cash).
        episode_length: Steps per episode.
        tick_size: Minimum price increment.
        fee_rate: Proportional transaction fee.
        initial_prices: Starting fundamental price per asset.
        initial_cash: Starting portfolio cash value.
        drifts: GBM drift (mu) per asset.
        volatilities: GBM volatility (sigma) per asset.
        correlation_matrix: Asset correlation matrix (must be positive definite).
        regime: Regime state machine config.
        shocks: Pre-scheduled shock events.
    """

    num_assets: int = 5
    episode_length: int = 1000
    tick_size: float = 0.01
    fee_rate: float = 0.001
    initial_prices: list[float] = field(
        default_factory=lambda: [100.0, 100.0, 100.0, 100.0, 100.0]
    )
    initial_cash: float = 10_000.0  # small relative to the order books
    drifts: list[float] = field(
        default_factory=lambda: [0.0001, 0.0001, 0.0001, 0.0001, 0.0001]
    )
    volatilities: list[float] = field(
        default_factory=lambda: [0.002, 0.002, 0.002, 0.002, 0.002]
    )
    correlation_matrix: CorrelationMatrix = field(
        default_factory=lambda: np.eye(5, dtype=np.float64)
    )
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    shocks: list[Shock] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate that list lengths and matrix shape match num_assets."""
        n = self.num_assets
        if len(self.initial_prices) != n:
            raise ValueError(
                f"initial_prices length {len(self.initial_prices)} != num_assets {n}"
            )
        if len(self.drifts) != n:
            raise ValueError(f"drifts length {len(self.drifts)} != num_assets {n}")
        if len(self.volatilities) != n:
            raise ValueError(
                f"volatilities length {len(self.volatilities)} != num_assets {n}"
            )
        if self.correlation_matrix.shape != (n, n):
            raise ValueError(
                f"correlation_matrix shape {self.correlation_matrix.shape} != ({n}, {n})"
            )


@dataclass
class MarketMakerParams:
    """Market maker agent-specific parameters (Avellaneda-Stoikov).

    Attributes:
        base_gamma: Risk aversion parameter.
        max_inventory: Absolute position limit per asset.
        kappa: Estimated order arrival intensity. The quoted spread is about
            2 / kappa, so 40 gives 0.05 at prices around 100 (5 basis points).
    """

    base_gamma: float = 0.1
    max_inventory: int = 10000
    kappa: float = 40.0


@dataclass
class MomentumParams:
    """Momentum trader agent-specific parameters.

    Attributes:
        fast_ema_span: Fast EMA lookback period.
        slow_ema_span: Slow EMA lookback period.
        base_threshold: Signal trigger threshold.
        max_position: Absolute position limit.
    """

    fast_ema_span: int = 10
    slow_ema_span: int = 50
    base_threshold: float = 0.01
    max_position: int = 200


@dataclass
class MeanReversionParams:
    """Mean reversion trader agent-specific parameters.

    Attributes:
        rolling_window: Lookback window for mean and std computation.
        base_z_threshold: Z-score threshold to trigger trades.
        max_position: Absolute position limit per asset.
    """

    rolling_window: int = 50
    base_z_threshold: float = 1.5
    max_position: int = 200


@dataclass
class ManipulatorParams:
    """Manipulator agent-specific parameters (spoof-and-trade).

    Attributes:
        spoof_phase_min: Minimum steps in spoof phase.
        spoof_phase_max: Maximum steps in spoof phase.
        wait_phase_min: Minimum steps in wait phase.
        wait_phase_max: Maximum steps in wait phase.
        base_spoof_multiplier: Base multiplier for spoof order size.
    """

    spoof_phase_min: int = 3
    spoof_phase_max: int = 5
    wait_phase_min: int = 2
    wait_phase_max: int = 5
    base_spoof_multiplier: float = 10.0


@dataclass
class NoiseParams:
    """Noise trader agent-specific parameters.

    Attributes:
        do_nothing_prob: Probability of taking no action.
        buy_prob: Probability of placing a buy limit order.
        sell_prob: Probability of placing a sell limit order.
        cancel_prob: Probability of cancelling the oldest order.
        order_size_mu: LogNormal mu for order size.
        order_size_sigma: LogNormal sigma for order size.
        max_order_size: Hard cap on order size.
        price_deviation_ticks: Max random tick offset from mid price.
    """

    do_nothing_prob: float = 0.40
    buy_prob: float = 0.25
    sell_prob: float = 0.25
    cancel_prob: float = 0.10
    order_size_mu: float = 2.0
    order_size_sigma: float = 1.0
    max_order_size: int = 50
    price_deviation_ticks: int = 5


@dataclass
class InstitutionalParams:
    """Institutional investor agent-specific parameters (TWAP).

    Attributes:
        base_target_shares: Absolute target size (sign chosen randomly).
        volatility_adaptive: Whether to halve pace on high volatility.
        volatility_threshold: Multiplier above which pace is halved.
    """

    base_target_shares: int = 5000
    volatility_adaptive: bool = True
    volatility_threshold: float = 2.0


# Union of all agent-specific params for type narrowing
AgentSpecificParams = (
    MarketMakerParams
    | MomentumParams
    | MeanReversionParams
    | ManipulatorParams
    | NoiseParams
    | InstitutionalParams
)

# Map from agent type to its default params
AGENT_DEFAULT_PARAMS: dict[AgentType, type[AgentSpecificParams]] = {
    AgentType.MARKET_MAKER: MarketMakerParams,
    AgentType.MOMENTUM: MomentumParams,
    AgentType.MEAN_REVERSION: MeanReversionParams,
    AgentType.MANIPULATOR: ManipulatorParams,
    AgentType.NOISE: NoiseParams,
    AgentType.INSTITUTIONAL: InstitutionalParams,
}


@dataclass
class AgentConfig:
    """Configuration for a single agent type in the zoo.

    Attributes:
        agent_type: Which agent type this configures.
        count: How many instances of this agent type to create.
        rl_enabled: Whether to use RL v2 (True) or rule-based v1 (False).
        aggressiveness: Multiplicative scaling on agent behavior.
        params: Agent-type-specific parameters.
    """

    agent_type: AgentType = AgentType.NOISE
    count: int = 0
    rl_enabled: bool = False
    aggressiveness: float = 1.0
    params: AgentSpecificParams = field(default_factory=NoiseParams)


@dataclass
class StudentConfig:
    """Student agent architecture and training configuration.

    Attributes:
        hidden_dim: Transformer and LSTM hidden dimension.
        num_layers: Number of Transformer encoder layers.
        num_heads: Number of attention heads.
        lstm_hidden: LSTM hidden state dimension.
        dropout: Dropout rate in Transformer.
        lr: Learning rate for PPO.
        turnover_penalty: Lambda for turnover cost in reward.
        drawdown_penalty: Lambda for drawdown cost in reward.
        drawdown_threshold: Drawdown fraction before penalty activates.
        dsr_eta: EMA decay for Differential Sharpe Ratio.
        imitation_pretrain: Whether to do behavioral cloning first.
        imitation_lr: Learning rate for imitation pre-training.
        imitation_epochs: Number of epochs for imitation pre-training.
        imitation_batch_size: Batch size for imitation pre-training.
        max_single_asset_weight: Per-stock diversification cap.
        min_cash_weight: Minimum cash allocation.
        normalize_observations: Scale raw observations before the network.
        observe_portfolio: Let the policy see its own portfolio value and cash
            share. In direct training these inputs follow from its own earlier
            decisions, and the student learned to repeat them ("in cash, so stay
            in cash") instead of reacting to the market.
        algorithm: "direct" maximizes the episode's Sharpe ratio by gradient
            ascent, "ppo" uses proximal policy optimization.
        direct_max_grad_norm: Gradient clipping threshold of direct training.
            Typical gradient norms are around 0.05. Single markets chosen by a
            teacher produce much larger ones, which could push the policy into a
            constant output from which it did not recover.
    """

    hidden_dim: int = 128
    num_layers: int = 3
    num_heads: int = 4
    dim_ff: int | None = None  # FFN dimension; None = 4x hidden_dim
    lstm_hidden: int = 128
    dropout: float = 0.1
    normalize_observations: bool = True
    observe_portfolio: bool = False
    algorithm: str = "direct"
    direct_max_grad_norm: float = 0.05
    lr: float = 3e-4
    turnover_penalty: float = 0.001
    drawdown_penalty: float = 0.5
    drawdown_threshold: float = 0.08
    dsr_eta: float = 0.01
    imitation_pretrain: bool = True
    imitation_lr: float = 1e-3
    imitation_epochs: int = 50
    imitation_batch_size: int = 256
    max_single_asset_weight: float = 0.30
    min_cash_weight: float = 0.05


@dataclass
class TeacherConfig:
    """Teacher agent configuration.

    Attributes:
        type: Teacher algorithm to use.
        warmup_sharpe_threshold: Sharpe ratio that ends the warmup in the base
            market, measured as the lead over equal weight on the reference
            market if there is one.
        improvement_weight: Weight of improvement signal in ZPD reward.
        difficulty_weight: Weight of difficulty signal in ZPD reward.
        diversity_weight: Weight of diversity signal in ZPD reward.
        zpd_target_base: Base difficulty target (anneals with progress).
        zpd_target_slope: Slope of difficulty target annealing.
        zpd_sigma: Gaussian width for difficulty signal.
        lr: Learning rate for PPO teacher.
        entropy_coeff: Entropy bonus coefficient.
        burn_in_iterations: Outer iterations before teacher backprop starts.
        collapse_entropy_threshold: Entropy below which collapse is detected.
        collapse_patience: Consecutive iterations below threshold before action.
        initial_random_configs: Number of random configs for BO teacher.
    """

    type: TeacherType = TeacherType.PPO
    warmup_sharpe_threshold: float = 0.0
    warmup_max_iters: int = 500
    improvement_weight: float = 0.5
    difficulty_weight: float = 0.3
    diversity_weight: float = 0.2
    zpd_target_base: float = 0.3
    zpd_target_slope: float = 0.3
    zpd_sigma: float = 0.3
    lr: float = 3e-4
    entropy_coeff: float = 0.05
    burn_in_iterations: int = 50
    collapse_entropy_threshold: float = 0.5
    collapse_patience: int = 100
    initial_random_configs: int = 50


@dataclass
class PPOConfig:
    """PPO algorithm hyperparameters (shared by student and zoo agents).

    Attributes:
        lr: Learning rate.
        clip_eps: Clipped surrogate objective epsilon.
        entropy_coeff: Entropy bonus weight.
        value_coeff: Value loss weight.
        gae_lambda: GAE lambda for advantage estimation.
        gamma: Discount factor.
        num_minibatches: Number of minibatches per PPO update.
        update_epochs: Gradient steps per rollout batch.
        max_grad_norm: Gradient clipping threshold.
        rollout_length: Steps collected per rollout.
    """

    lr: float = 3e-4
    clip_eps: float = 0.2
    entropy_coeff: float = 0.01
    value_coeff: float = 0.5
    gae_lambda: float = 0.95
    gamma: float = 0.99
    num_minibatches: int = 4
    update_epochs: int = 10
    max_grad_norm: float = 0.5
    rollout_length: int = 1000
    target_kl: float | None = 0.015  # KL early stopping threshold (None to disable)
    seq_len: int = 16  # Sequence chunk length for LSTM BPTT (0 = no LSTM, shuffled minibatches)


@dataclass
class TrainingConfig:
    """Training pipeline configuration.

    Attributes:
        total_student_steps: Maximum student training steps.
        outer_iterations: Teacher outer loop iterations.
        zoo_training_steps: Steps per zoo agent RL training phase.
        zoo_max_steps: Maximum steps before fallback to rule-based.
        zoo_eval_interval: Steps between convergence checks.
        zoo_eval_window: Number of episodes for convergence rolling window.
        checkpoint_every: Save checkpoint every N episodes/iterations.
        eval_every: Run evaluation every N episodes/iterations.
    """

    total_student_steps: int = 1_000_000
    outer_iterations: int = 5_000
    zoo_training_steps: int = 500_000
    zoo_max_steps: int = 600_000
    zoo_eval_interval: int = 50_000
    zoo_eval_window: int = 50
    checkpoint_every: int = 100
    eval_every: int = 50


@dataclass
class EvalConfig:
    """Evaluation configuration.

    Attributes:
        seeds: Random seeds for evaluation runs.
        num_eval_episodes: Episodes per evaluation run.
    """

    seeds: list[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    num_eval_episodes: int = 50


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration aggregating all sub-configs.

    Attributes:
        name: Experiment name for W&B and checkpoints.
        seed: Global random seed.
        wandb_project: W&B project name.
        wandb_entity: W&B entity (user or team).
        tags: Experiment tags for W&B filtering.
        market: Market environment configuration.
        student: Student agent configuration.
        teacher: Teacher agent configuration.
        agents: Per-type agent configurations.
        ppo: PPO hyperparameters.
        training: Training pipeline configuration.
        evaluation: Evaluation configuration.
    """

    name: str = "atsm-default"
    seed: int = 42
    wandb_project: str = "atsm"
    wandb_entity: str = ""
    tags: list[str] = field(default_factory=list)
    market: MarketConfig = field(default_factory=MarketConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    agents: list[AgentConfig] = field(default_factory=list)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)


# ---------------------------------------------------------------------------
# Runtime data structures
# ---------------------------------------------------------------------------


@dataclass
class EpisodeMetrics:
    """Metrics collected at the end of a single episode.

    Attributes:
        sharpe: Annualized Sharpe ratio.
        sortino: Annualized Sortino ratio.
        max_drawdown: Maximum drawdown fraction.
        total_return: Cumulative episode return.
        win: Whether episode return was positive.
        turnover: Total portfolio turnover (L1 norm sum).
        num_trades: Number of trades executed.
        final_portfolio_value: Portfolio value at episode end.
    """

    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0
    total_return: float = 0.0
    win: bool = False
    turnover: float = 0.0
    num_trades: int = 0
    final_portfolio_value: float = 0.0


@dataclass
class TeacherObservation:
    """Structured teacher observation before flattening to 200-dim vector.

    Attributes:
        student_sharpe_history: Last 20 episode Sharpe ratios.
        student_sortino_history: Last 20 episode Sortino ratios.
        student_drawdown_history: Last 20 episode max drawdowns.
        student_winrate_history: Last 20 episode win indicators.
        student_return_history: Last 20 episode average returns.
        student_volatility_history: Last 20 episode return volatilities.
        per_regime_performance: 9 values (3 regimes x {mean, min, max} Sharpe).
        per_agent_difficulty: 6 values (Sharpe vs each agent type).
        curriculum_embedding: 64-dim embedding of recent configs.
        training_progress: Fraction of training completed [0, 1].
    """

    student_sharpe_history: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    student_sortino_history: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    student_drawdown_history: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    student_winrate_history: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    student_return_history: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    student_volatility_history: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    per_regime_performance: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(9, dtype=np.float64)
    )
    per_agent_difficulty: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(6, dtype=np.float64)
    )
    curriculum_embedding: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(64, dtype=np.float64)
    )
    training_progress: float = 0.0

    def flatten(self) -> NDArray[np.float64]:
        """Flatten to a 200-dim observation vector.

        Returns:
            A 200-element numpy array suitable for the teacher's policy network.
        """
        return np.concatenate(
            [
                self.student_sharpe_history,
                self.student_sortino_history,
                self.student_drawdown_history,
                self.student_winrate_history,
                self.student_return_history,
                self.student_volatility_history,
                self.per_regime_performance,
                self.per_agent_difficulty,
                self.curriculum_embedding,
                np.array([self.training_progress], dtype=np.float64),
            ]
        )


# ---------------------------------------------------------------------------
# Observation dimension constants (for documentation and validation)
# ---------------------------------------------------------------------------

# Per-asset observation breakdown
PER_ASSET_L2_BOOK: int = 20  # 5 bid price+qty + 5 ask price+qty
PER_ASSET_PRICE_HISTORY: int = 50
PER_ASSET_VOLUME_HISTORY: int = 50
PER_ASSET_RETURNS: int = 28
PER_ASSET_DIM: int = (
    PER_ASSET_L2_BOOK
    + PER_ASSET_PRICE_HISTORY
    + PER_ASSET_VOLUME_HISTORY
    + PER_ASSET_RETURNS
)  # = 148

# Global features
GLOBAL_FEATURES_DIM: int = 25

# Opponent modeling features
OPPONENT_FEATURES_DIM: int = 4

# Full observation dimensions
NUM_ASSETS: int = 5
INVENTORY_DIM: int = 1  # normalized inventory feature
SPOOF_COUNT_DIM: int = 1  # normalized active spoof count (manipulator needs this to learn CANCEL timing)
ZOO_OBS_DIM: int = PER_ASSET_DIM + 3 + OPPONENT_FEATURES_DIM + INVENTORY_DIM + SPOOF_COUNT_DIM  # 148 + 3 + 4 + 1 + 1 = 157
STUDENT_OBS_DIM: int = (
    NUM_ASSETS * PER_ASSET_DIM + GLOBAL_FEATURES_DIM + OPPONENT_FEATURES_DIM
)  # 5*148 + 25 + 4 = 769
TEACHER_OBS_DIM: int = 200

# Action dimensions
STUDENT_ACTION_DIM: int = NUM_ASSETS + 1  # 5 stocks + cash = 6
TEACHER_DISCRETE_DIMS: list[int] = [11, 11, 11, 6, 11, 4, 3, 6]  # 8 categoricals
TEACHER_CONTINUOUS_DIM: int = 19
TEACHER_ACTION_DIM: int = (
    len(TEACHER_DISCRETE_DIMS) + TEACHER_CONTINUOUS_DIM
)  # 8 + 19 = 27
