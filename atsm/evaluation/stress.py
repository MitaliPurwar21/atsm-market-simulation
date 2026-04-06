"""Stress scenarios for evaluating student robustness.

Defines 9 extreme market configurations that test whether the student agent
can handle adversarial conditions it was not explicitly trained on. Each
scenario returns a StressScenario containing a MarketConfig and agent configs.

Scenarios cover: herding, liquidity crises, manipulation, regime stress,
flash crashes, correlation breakdown, high friction, combined stress, and
maximum agent diversity.

Source: PLAN Part 9, lines 788-810
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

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


@dataclass
class StressScenario:
    """A named stress test configuration.

    Attributes:
        name: Machine-readable identifier (used in get_stress_scenario).
        description: Human-readable description of what this scenario tests.
        market_config: Market environment configuration.
        agent_configs: List of agent configurations for the zoo.
    """

    name: str
    description: str
    market_config: MarketConfig
    agent_configs: list[AgentConfig] = field(default_factory=list)


def _high_corr_matrix(off_diag: float = 0.8) -> np.ndarray:
    """Build a 5x5 correlation matrix with uniform off-diagonal values.

    Args:
        off_diag: Off-diagonal correlation value.

    Returns:
        5x5 positive semi-definite correlation matrix.
    """
    mat = np.full((5, 5), off_diag, dtype=np.float64)
    np.fill_diagonal(mat, 1.0)
    return mat


# ---------------------------------------------------------------------------
# Scenario 1: Momentum Herding
# ---------------------------------------------------------------------------


def momentum_herding() -> StressScenario:
    """80% momentum traders causing herding and potential crashes.

    Tests whether the student can survive when most participants are
    trend-followers, which amplifies price movements and can trigger
    cascading sell-offs.

    Returns:
        StressScenario with momentum-dominated population.
    """
    return StressScenario(
        name="momentum_herding",
        description="80% momentum traders causing herding and potential crashes",
        market_config=MarketConfig(),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MOMENTUM,
                count=8,
                aggressiveness=1.8,
                params=MomentumParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=1,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=1,
                params=NoiseParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 2: Liquidity Withdrawal
# ---------------------------------------------------------------------------


def liquidity_withdrawal() -> StressScenario:
    """Near-total market maker withdrawal, causing a liquidity crisis.

    Tests whether the student can handle wide spreads and illiquidity
    when market makers are barely providing quotes. Uses 1 MM with
    minimal aggressiveness (0.1) to approximate dynamic withdrawal.

    Source: PLAN Scenario 3

    Returns:
        StressScenario with minimal market making and elevated volatility.
    """
    return StressScenario(
        name="liquidity_withdrawal",
        description="Near-total market maker withdrawal, causing a liquidity crisis",
        market_config=MarketConfig(
            volatilities=[0.004] * 5,
        ),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=1,
                aggressiveness=0.1,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MOMENTUM,
                count=3,
                params=MomentumParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MEAN_REVERSION,
                count=3,
                params=MeanReversionParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=3,
                params=NoiseParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 3: Manipulator Dominance
# ---------------------------------------------------------------------------


def manipulator_dominance() -> StressScenario:
    """Multiple aggressive manipulators spoofing the market.

    Tests whether the student can avoid being deceived by fake orders
    and exploit manipulator patterns rather than falling victim to them.

    Returns:
        StressScenario with 3 high-aggressiveness manipulators.
    """
    return StressScenario(
        name="manipulator_dominance",
        description="Multiple aggressive manipulators spoofing the market",
        market_config=MarketConfig(),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MANIPULATOR,
                count=3,
                aggressiveness=2.0,
                params=ManipulatorParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=1,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=2,
                params=NoiseParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 4: Crisis Regime
# ---------------------------------------------------------------------------


def crisis_regime() -> StressScenario:
    """Forced CRISIS regime with high volatility and correlated assets.

    Tests whether the student can manage risk when all assets move
    together and volatility is 3x normal.

    Returns:
        StressScenario in CRISIS regime with high correlations.
    """
    return StressScenario(
        name="crisis_regime",
        description="Forced CRISIS regime with high volatility and correlated assets",
        market_config=MarketConfig(
            volatilities=[0.006] * 5,
            correlation_matrix=_high_corr_matrix(0.95),
            regime=RegimeConfig(initial=Regime.CRISIS),
        ),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=2,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=2,
                params=NoiseParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MOMENTUM,
                count=1,
                params=MomentumParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 5: Flash Crash
# ---------------------------------------------------------------------------


def flash_crash() -> StressScenario:
    """Multiple large negative shocks in rapid succession.

    Tests whether the student can survive sudden price drops and recover
    without panic selling at the bottom.

    Returns:
        StressScenario with 3 negative shocks at steps 200, 400, 600.
    """
    shocks = [
        Shock(
            timestep=step,
            affected_asset_ids=[0, 1, 2, 3, 4],
            magnitude=-0.15,
            volatility_multiplier=3.0,
            duration_steps=50,
        )
        for step in [200, 400, 600]
    ]

    return StressScenario(
        name="flash_crash",
        description="Multiple large negative shocks in rapid succession",
        market_config=MarketConfig(shocks=shocks),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=2,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MOMENTUM,
                count=2,
                params=MomentumParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=2,
                params=NoiseParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 6: Correlation Breakdown
# ---------------------------------------------------------------------------


def correlation_breakdown() -> StressScenario:
    """Normally uncorrelated assets suddenly become highly correlated.

    Tests whether the student's diversification strategy survives when
    correlations spike and previously independent assets move in lockstep.

    Returns:
        StressScenario with near-zero correlations and a systemic shock.
    """
    # Near-zero initial correlations
    corr = np.eye(5, dtype=np.float64) + 0.05 * (
        np.ones((5, 5), dtype=np.float64) - np.eye(5, dtype=np.float64)
    )

    shock = Shock(
        timestep=300,
        affected_asset_ids=[0, 1, 2, 3, 4],
        magnitude=-0.10,
        volatility_multiplier=4.0,
        duration_steps=100,
    )

    return StressScenario(
        name="correlation_breakdown",
        description="Normally uncorrelated assets suddenly become highly correlated",
        market_config=MarketConfig(
            correlation_matrix=corr,
            shocks=[shock],
        ),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=2,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=2,
                params=NoiseParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MEAN_REVERSION,
                count=1,
                params=MeanReversionParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 7: High Fees
# ---------------------------------------------------------------------------


def high_fees() -> StressScenario:
    """Extreme transaction costs (50 basis points).

    Tests whether the student can adapt its trading frequency and
    rebalancing behavior to avoid being eaten by fees.

    Returns:
        StressScenario with fee_rate = 0.005 (5x normal).
    """
    return StressScenario(
        name="high_fees",
        description="Extreme transaction costs (50 basis points)",
        market_config=MarketConfig(fee_rate=0.005),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=2,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MOMENTUM,
                count=2,
                params=MomentumParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=2,
                params=NoiseParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MEAN_REVERSION,
                count=1,
                params=MeanReversionParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 8: Mixed Stress
# ---------------------------------------------------------------------------


def mixed_stress() -> StressScenario:
    """Combination: crisis regime + manipulators + shocks.

    The most challenging scenario, combining regime stress, adversarial
    agents, and sudden shocks simultaneously.

    Returns:
        StressScenario with CRISIS regime, manipulators, and a large shock.
    """
    shock = Shock(
        timestep=500,
        affected_asset_ids=[0, 1, 2, 3, 4],
        magnitude=-0.20,
        volatility_multiplier=3.0,
        duration_steps=100,
    )

    return StressScenario(
        name="mixed_stress",
        description="Combination: crisis regime + manipulators + shocks",
        market_config=MarketConfig(
            volatilities=[0.005] * 5,
            regime=RegimeConfig(initial=Regime.CRISIS),
            shocks=[shock],
        ),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MANIPULATOR,
                count=2,
                aggressiveness=1.8,
                params=ManipulatorParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=1,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=3,
                params=NoiseParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Scenario 9: Adversarial Population
# ---------------------------------------------------------------------------


def adversarial_population() -> StressScenario:
    """Maximum diversity: all agent types at high aggressiveness.

    Tests whether the student can handle a chaotic market with every
    type of participant behaving aggressively simultaneously.

    Returns:
        StressScenario with 2 of each agent type at aggressiveness 1.5.
    """
    return StressScenario(
        name="adversarial_population",
        description="Maximum diversity: all agent types at high aggressiveness",
        market_config=MarketConfig(volatilities=[0.003] * 5),
        agent_configs=[
            AgentConfig(
                agent_type=AgentType.MARKET_MAKER,
                count=2,
                aggressiveness=1.5,
                params=MarketMakerParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MOMENTUM,
                count=2,
                aggressiveness=1.5,
                params=MomentumParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MEAN_REVERSION,
                count=2,
                aggressiveness=1.5,
                params=MeanReversionParams(),
            ),
            AgentConfig(
                agent_type=AgentType.MANIPULATOR,
                count=2,
                aggressiveness=1.5,
                params=ManipulatorParams(),
            ),
            AgentConfig(
                agent_type=AgentType.NOISE,
                count=2,
                aggressiveness=1.5,
                params=NoiseParams(),
            ),
            AgentConfig(
                agent_type=AgentType.INSTITUTIONAL,
                count=2,
                aggressiveness=1.5,
                params=InstitutionalParams(),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_SCENARIO_FACTORIES = [
    momentum_herding,
    liquidity_withdrawal,
    manipulator_dominance,
    crisis_regime,
    flash_crash,
    correlation_breakdown,
    high_fees,
    mixed_stress,
    adversarial_population,
]


def get_all_stress_scenarios() -> list[StressScenario]:
    """Return all 9 stress scenarios.

    Returns:
        List of StressScenario instances, one per factory function.
    """
    return [factory() for factory in _SCENARIO_FACTORIES]


def get_stress_scenario(name: str) -> StressScenario:
    """Get a specific stress scenario by name.

    Args:
        name: Machine-readable scenario name (e.g., 'flash_crash').

    Returns:
        The matching StressScenario.

    Raises:
        ValueError: If no scenario matches the given name.
    """
    available: list[str] = []
    for factory in _SCENARIO_FACTORIES:
        scenario = factory()
        available.append(scenario.name)
        if scenario.name == name:
            return scenario
    raise ValueError(
        f"Unknown stress scenario '{name}'. Available: {available}"
    )
