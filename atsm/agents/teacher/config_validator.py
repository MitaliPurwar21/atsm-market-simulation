"""Teacher config validation: raw actions -> valid MarketConfig.

Takes the teacher's 27-dim output (8 discrete + 19 continuous) and
produces a validated, usable MarketConfig. Applies:
- Clamping continuous values to valid ranges
- Higham projection for correlation matrix
- Minimum population enforcement (>= 3 agents, >= 1 market maker)

Source: PLAN Part 6, lines 520-557
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from atsm.core.constants import (
    AGGRESSIVENESS_MAX,
    AGGRESSIVENESS_MIN,
    FEE_RATE_MAX,
    FEE_RATE_MIN,
    MIN_MARKET_MAKERS,
    MIN_TOTAL_AGENTS,
    SHOCK_MAGNITUDE_MAX,
    SHOCK_MAGNITUDE_MIN,
    VOLATILITY_SCALE_MAX,
    VOLATILITY_SCALE_MIN,
)
from atsm.core.types import (
    AgentConfig,
    AgentType,
    InstitutionalParams,
    ManipulatorParams,
    MarketConfig,
    MarketMakerParams,
    MeanReversionParams,
    MomentumParams,
    NoiseParams,
    Regime,
    RegimeConfig,
    Shock,
)
from atsm.envs.price_process import higham_nearest_correlation


def _scale_continuous(x: float, low: float, high: float) -> float:
    """Scale a value from [-1, 1] to [low, high].

    Args:
        x: Raw value in [-1, 1].
        low: Target range lower bound.
        high: Target range upper bound.

    Returns:
        Scaled value in [low, high].
    """
    x = max(-1.0, min(1.0, x))
    return (x + 1.0) / 2.0 * (high - low) + low


def validate_teacher_config(
    discrete_actions: NDArray[np.int64],
    continuous_actions: NDArray[np.float64],
    base_config: MarketConfig | None = None,
) -> tuple[MarketConfig, list[AgentConfig], NDArray[np.float64]]:
    """Convert raw teacher actions into a validated MarketConfig.

    Args:
        discrete_actions: 8 discrete action values.
            [0]: market_maker count (0-10)
            [1]: momentum count (0-10)
            [2]: mean_reversion count (0-10)
            [3]: manipulator count (0-5)
            [4]: noise count (0-10)
            [5]: institutional count (0-3)
            [6]: regime (0=BULL, 1=BEAR, 2=CRISIS)
            [7]: shock count (0-5)
        continuous_actions: 19 continuous values in [-1, 1].
            [0:6]: aggressiveness per agent type -> [0.1, 2.0]
            [6:16]: correlation upper triangle (10 values)
            [16]: fee rate -> [0.0001, 0.005]
            [17]: shock magnitude -> [0.01, 0.20]
            [18]: volatility scale -> [0.1, 3.0]
        base_config: Base MarketConfig to inherit defaults from.

    Returns:
        Tuple of (market_config, agent_configs, config_vector):
            market_config: Validated MarketConfig.
            agent_configs: List of AgentConfig for population builder.
            config_vector: 27-dim flattened config for diversity calculation.

    Source: PLAN Part 6, lines 520-557
    """
    if base_config is None:
        base_config = MarketConfig()

    c = continuous_actions

    # --- Decode discrete actions ---
    agent_counts = {
        AgentType.MARKET_MAKER: int(discrete_actions[0]),
        AgentType.MOMENTUM: int(discrete_actions[1]),
        AgentType.MEAN_REVERSION: int(discrete_actions[2]),
        AgentType.MANIPULATOR: int(discrete_actions[3]),
        AgentType.NOISE: int(discrete_actions[4]),
        AgentType.INSTITUTIONAL: int(discrete_actions[5]),
    }
    regime_idx = int(discrete_actions[6])
    shock_count = int(discrete_actions[7])

    # --- Enforce minimum population ---
    # Source: PLAN Part 6, lines 555-556
    if agent_counts[AgentType.MARKET_MAKER] < MIN_MARKET_MAKERS:
        agent_counts[AgentType.MARKET_MAKER] = MIN_MARKET_MAKERS
    total = sum(agent_counts.values())
    while total < MIN_TOTAL_AGENTS:
        agent_counts[AgentType.NOISE] += 1
        total += 1

    # --- Decode continuous actions ---
    # Aggressiveness: 6 values -> [0.1, 2.0]
    aggressiveness = {
        AgentType.MARKET_MAKER: _scale_continuous(
            float(c[0]), AGGRESSIVENESS_MIN, AGGRESSIVENESS_MAX
        ),
        AgentType.MOMENTUM: _scale_continuous(
            float(c[1]), AGGRESSIVENESS_MIN, AGGRESSIVENESS_MAX
        ),
        AgentType.MEAN_REVERSION: _scale_continuous(
            float(c[2]), AGGRESSIVENESS_MIN, AGGRESSIVENESS_MAX
        ),
        AgentType.MANIPULATOR: _scale_continuous(
            float(c[3]), AGGRESSIVENESS_MIN, AGGRESSIVENESS_MAX
        ),
        AgentType.NOISE: _scale_continuous(
            float(c[4]), AGGRESSIVENESS_MIN, AGGRESSIVENESS_MAX
        ),
        AgentType.INSTITUTIONAL: _scale_continuous(
            float(c[5]), AGGRESSIVENESS_MIN, AGGRESSIVENESS_MAX
        ),
    }

    # Correlation upper triangle: up to 10 values -> Higham projected matrix
    raw_corr_values = c[6:16]  # 10 slots in the action space
    corr_matrix = np.eye(base_config.num_assets, dtype=np.float64)
    n = base_config.num_assets
    for idx, (i, j) in enumerate(
        (i, j) for i in range(n) for j in range(i + 1, n)
    ):
        if idx < len(raw_corr_values):
            val = float(np.clip(raw_corr_values[idx], -1.0, 1.0))
        else:
            val = 0.0  # default to uncorrelated if not enough action dims
        corr_matrix[i, j] = val
        corr_matrix[j, i] = val
    corr_matrix = higham_nearest_correlation(corr_matrix)

    # Fee rate -> [0.0001, 0.005]
    fee_rate = _scale_continuous(float(c[16]), FEE_RATE_MIN, FEE_RATE_MAX)

    # Shock magnitude -> [0.01, 0.20]
    shock_magnitude = _scale_continuous(
        float(c[17]), SHOCK_MAGNITUDE_MIN, SHOCK_MAGNITUDE_MAX
    )

    # Volatility scale -> [0.1, 3.0]
    volatility_scale = _scale_continuous(
        float(c[18]), VOLATILITY_SCALE_MIN, VOLATILITY_SCALE_MAX
    )

    # --- Build shocks from shock_count and shock_magnitude ---
    shocks: list[Shock] = []
    if shock_count > 0:
        ep_len = base_config.episode_length
        # Distribute shocks evenly across the middle 50% of the episode
        # to avoid shocks at the very start or end
        start_window = ep_len // 4
        end_window = 3 * ep_len // 4
        window_size = end_window - start_window
        for s in range(shock_count):
            timestep = start_window + int(window_size * (s + 0.5) / shock_count)
            shocks.append(Shock(
                timestep=timestep,
                affected_asset_ids=list(range(base_config.num_assets)),
                magnitude=-shock_magnitude,  # negative = crash
                volatility_multiplier=2.0 + shock_magnitude * 5.0,  # scales with severity
                duration_steps=max(20, ep_len // 20),
            ))

    # --- Build MarketConfig ---
    market_config = MarketConfig(
        num_assets=base_config.num_assets,
        episode_length=base_config.episode_length,
        tick_size=base_config.tick_size,
        fee_rate=fee_rate,
        initial_prices=base_config.initial_prices,
        initial_cash=base_config.initial_cash,
        drifts=base_config.drifts,
        volatilities=[v * volatility_scale for v in base_config.volatilities],
        correlation_matrix=corr_matrix,
        regime=RegimeConfig(initial=Regime(regime_idx)),
        shocks=shocks,
    )

    # --- Build AgentConfigs ---
    from atsm.core.types import AgentSpecificParams

    agent_type_params: dict[AgentType, AgentSpecificParams] = {
        AgentType.MARKET_MAKER: MarketMakerParams(),
        AgentType.MOMENTUM: MomentumParams(),
        AgentType.MEAN_REVERSION: MeanReversionParams(),
        AgentType.MANIPULATOR: ManipulatorParams(),
        AgentType.NOISE: NoiseParams(),
        AgentType.INSTITUTIONAL: InstitutionalParams(),
    }

    agent_configs = []
    for agent_type, count in agent_counts.items():
        if count > 0:
            agent_configs.append(
                AgentConfig(
                    agent_type=agent_type,
                    count=count,
                    aggressiveness=aggressiveness[agent_type],
                    params=agent_type_params[agent_type],
                )
            )

    # --- Build config vector for diversity calculation ---
    # Use enforced agent counts (post-minimum enforcement), not raw discrete actions
    enforced_discrete = np.array(
        [
            agent_counts[AgentType.MARKET_MAKER],
            agent_counts[AgentType.MOMENTUM],
            agent_counts[AgentType.MEAN_REVERSION],
            agent_counts[AgentType.MANIPULATOR],
            agent_counts[AgentType.NOISE],
            agent_counts[AgentType.INSTITUTIONAL],
            regime_idx,
            shock_count,
        ],
        dtype=np.float64,
    )
    config_vector = np.concatenate([enforced_discrete, continuous_actions])

    return market_config, agent_configs, config_vector


def get_easy_config() -> tuple[MarketConfig, list[AgentConfig]]:
    """Return the fixed easy config used during curriculum warm-up.

    Config: 2 market makers, 3 noise traders, 0 manipulators,
    low volatility, no shocks.

    Source: PLAN Part 6, lines 636-638

    Returns:
        Tuple of (market_config, agent_configs).
    """
    market_config = MarketConfig(
        volatilities=[0.001] * 5,  # low volatility
    )

    agent_configs = [
        AgentConfig(
            agent_type=AgentType.MARKET_MAKER,
            count=2,
            aggressiveness=1.0,
            params=MarketMakerParams(),
        ),
        AgentConfig(
            agent_type=AgentType.NOISE,
            count=3,
            aggressiveness=1.0,
            params=NoiseParams(),
        ),
    ]

    return market_config, agent_configs
