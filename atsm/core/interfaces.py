"""Abstract base classes for agents, teachers, and environments.

Every agent, teacher, and environment in the ATSM framework inherits from
one of these ABCs. This ensures a consistent interface across rule-based v1
agents, RL v2 agents, and all environment variants.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from atsm.core.types import (
    AgentConfig,
    AgentID,
    AgentType,
    AssetID,
    EpisodeMetrics,
    ExperimentConfig,
    MarketConfig,
    Order,
    OrderID,
    TeacherConfig,
    Trade,
)

# ---------------------------------------------------------------------------
# Base Agent
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """Abstract base class for all agents (zoo, student, teacher).

    All agents use per-agent RNG: self.rng = np.random.default_rng(seed).
    Never use global np.random.

    Attributes:
        agent_id: Unique identifier for this agent instance.
        agent_type: Which type of agent this is.
        config: Agent-specific configuration.
        rng: Per-agent random number generator for reproducibility.
    """

    def __init__(
        self,
        agent_id: AgentID,
        agent_type: AgentType,
        config: AgentConfig,
        seed: int = 42,
    ) -> None:
        """Initialize the base agent.

        Args:
            agent_id: Unique identifier for this agent instance.
            agent_type: Which type of agent this is.
            config: Agent-specific configuration.
            seed: Random seed for this agent's RNG.
        """
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.config = config
        self.rng = np.random.default_rng(seed)
        self._state: NDArray[np.float64] | None = None

    @abstractmethod
    def observe(self, state: NDArray[np.float64]) -> None:
        """Store current market observation.

        Called once per timestep before cancel_orders() and act().

        Args:
            state: Market observation vector. Shape depends on environment:
                (155,) for zoo agents in SingleAssetMarketEnv,
                (769,) for student in MultiAssetMarketEnv.
        """

    @abstractmethod
    def act(self) -> list[Order]:
        """Produce orders for this timestep.

        Called after observe() and cancel_orders(). Returns a list of Order
        objects to submit to the order book.

        Returns:
            List of orders to submit. May be empty.
        """

    def cancel_orders(self) -> list[OrderID]:
        """Return order IDs to cancel before acting.

        Called after observe() but before act() each timestep. Default
        implementation returns an empty list (no cancellations).

        Returns:
            List of order IDs to cancel. May be empty.
        """
        return []

    def update(self, reward: float, done: bool) -> None:
        """Learning update after environment step.

        No-op for rule-based agents. RL agents override this to store
        transitions and perform policy updates.

        Args:
            reward: Reward signal from the environment.
            done: Whether the episode has terminated or been truncated.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset agent state for a new episode.

        Must clear any episode-specific state (positions, internal buffers,
        LSTM hidden states for RL agents, etc.).
        """

    def _get_mid(self, asset_id: AssetID) -> float:
        """Extract mid-price for an asset from the current observation.

        Helper method for agents that need the mid-price to compute
        their strategies. Subclasses may override for environment-specific
        observation layouts.

        Args:
            asset_id: Index of the asset (0 to num_assets - 1).

        Returns:
            Mid-price estimate for the given asset.

        Raises:
            RuntimeError: If observe() has not been called yet.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called before _get_mid()")
        # Default: first price in the L2 book section for this asset.
        # Per-asset block is 148 floats; L2 book starts at offset 0 within each block.
        # Bid prices at indices 0, 2, 4, 6, 8; Ask prices at 1, 3, 5, 7, 9.
        # Mid = (best_bid + best_ask) / 2
        offset = asset_id * 148
        best_bid = self._state[offset]
        best_ask = self._state[offset + 1]
        return float((best_bid + best_ask) / 2.0)

    def _get_price_history(
        self, asset_id: AssetID, length: int = 50
    ) -> NDArray[np.float64]:
        """Extract recent price history for an asset from the current observation.

        Args:
            asset_id: Index of the asset (0 to num_assets - 1).
            length: Number of historical prices to return (max 50).

        Returns:
            Array of recent mid-prices, most recent last.

        Raises:
            RuntimeError: If observe() has not been called yet.
        """
        if self._state is None:
            raise RuntimeError("observe() must be called before _get_price_history()")
        # Price history starts at offset 20 within each 148-float per-asset block.
        offset = asset_id * 148 + 20
        return self._state[offset : offset + length].copy()


# ---------------------------------------------------------------------------
# Base Teacher
# ---------------------------------------------------------------------------


class BaseTeacher(ABC):
    """Abstract base class for all teacher variants (PPO, BO, Random).

    The teacher observes the student's performance history and outputs a
    27-dimensional market configuration vector (8 discrete + 19 continuous).

    Attributes:
        config: Teacher-specific configuration.
        rng: Per-teacher random number generator.
    """

    def __init__(self, config: TeacherConfig, seed: int = 42) -> None:
        """Initialize the base teacher.

        Args:
            config: Teacher configuration.
            seed: Random seed for the teacher's RNG.
        """
        self.config = config
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def act(
        self, observation: NDArray[np.float64]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Choose a market configuration given student performance history.

        Args:
            observation: 200-dim teacher observation vector.

        Returns:
            Tuple of (discrete_actions, continuous_actions):
                discrete_actions: shape (8,) integer array for agent counts,
                    regime, and shock count.
                continuous_actions: shape (19,) float array for aggressiveness,
                    correlations, fee rate, shock magnitude, volatility scale.
        """

    @abstractmethod
    def update(
        self,
        observation: NDArray[np.float64],
        discrete_actions: NDArray[np.int64],
        continuous_actions: NDArray[np.float64],
        reward: float,
        done: bool,
    ) -> dict[str, float]:
        """Update teacher policy after observing student episode outcome.

        Args:
            observation: 200-dim teacher observation used when acting.
            discrete_actions: Discrete actions taken.
            continuous_actions: Continuous actions taken.
            reward: ZPD reward signal.
            done: Whether outer training is complete.

        Returns:
            Dict of training metrics for W&B logging (e.g., policy_loss,
            value_loss, entropy).
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset teacher state for a new training run."""

    def decode_config(
        self,
        discrete_actions: NDArray[np.int64],
        continuous_actions: NDArray[np.float64],
    ) -> MarketConfig:
        """Decode raw teacher actions into a validated MarketConfig.

        Applies clamping, Higham projection for correlations, and enforces
        minimum population constraints (total agents >= 3, at least 1 market
        maker). Subclasses may override for custom validation.

        Args:
            discrete_actions: shape (8,) integer array.
            continuous_actions: shape (19,) float array in [-1, 1].

        Returns:
            A validated MarketConfig ready for environment construction.
        """
        # Decode discrete actions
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

        # Enforce minimum population: total >= 3, at least 1 market maker
        total = sum(agent_counts.values())
        if agent_counts[AgentType.MARKET_MAKER] < 1:
            agent_counts[AgentType.MARKET_MAKER] = 1
            total = sum(agent_counts.values())
        while total < 3:
            agent_counts[AgentType.NOISE] += 1
            total += 1

        # Decode continuous actions from [-1, 1] to valid ranges
        c = continuous_actions

        # Aggressiveness: 6 values, (x+1)/2 * 1.9 + 0.1 -> [0.1, 2.0]
        aggressiveness = (c[:6] + 1.0) / 2.0 * 1.9 + 0.1

        # Correlation upper triangle: 10 values (raw, will be Higham-projected)
        raw_corr = c[6:16]

        # Fee rate: (x+1)/2 * 0.0049 + 0.0001 -> [0.0001, 0.005]
        fee_rate = float((c[16] + 1.0) / 2.0 * 0.0049 + 0.0001)

        # Shock magnitude: (x+1)/2 * 0.19 + 0.01 -> [0.01, 0.20]
        shock_magnitude = float((c[17] + 1.0) / 2.0 * 0.19 + 0.01)

        # Volatility scale: (x+1)/2 * 2.9 + 0.1 -> [0.1, 3.0]
        volatility_scale = float((c[18] + 1.0) / 2.0 * 2.9 + 0.1)

        # Build correlation matrix from upper triangle
        corr_matrix = np.eye(5, dtype=np.float64)
        idx = 0
        for i in range(5):
            for j in range(i + 1, 5):
                corr_matrix[i, j] = float(raw_corr[idx])
                corr_matrix[j, i] = float(raw_corr[idx])
                idx += 1

        # Higham projection will be applied in price_process.py
        # For now, clamp off-diagonal to [-1, 1]
        np.clip(corr_matrix, -1.0, 1.0, out=corr_matrix)
        np.fill_diagonal(corr_matrix, 1.0)

        config = MarketConfig(
            fee_rate=fee_rate,
            volatilities=[v * volatility_scale for v in [0.002] * 5],
            correlation_matrix=corr_matrix,
        )
        # Regime and shocks will be applied by the environment
        return config


# ---------------------------------------------------------------------------
# Base Environment (protocol for type checking)
# ---------------------------------------------------------------------------


class BaseEnvironment(ABC):
    """Abstract base class for all ATSM Gymnasium environments.

    All environments follow the Gymnasium interface: reset() and step().
    This ABC provides the shared contract for type checking and documentation.

    Attributes:
        config: Market or experiment configuration.
    """

    def __init__(self, config: MarketConfig) -> None:
        """Initialize the environment.

        Args:
            config: Market configuration for this environment.
        """
        self.config = config

    @abstractmethod
    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Reset environment to initial state.

        Follows Gymnasium's reset() signature.

        Args:
            seed: Optional seed for the environment's RNG.
            options: Optional dict of reset options.

        Returns:
            Tuple of (observation, info):
                observation: Initial observation vector.
                info: Dict with auxiliary information.
        """

    @abstractmethod
    def step(
        self, action: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        """Execute one timestep in the environment.

        Follows Gymnasium's step() signature.

        Args:
            action: Agent's action for this timestep.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info):
                observation: Next observation vector.
                reward: Scalar reward signal.
                terminated: True if episode ended naturally.
                truncated: True if episode was cut short (e.g., max steps).
                info: Dict with auxiliary information (trades, metrics, etc.).
        """

    @abstractmethod
    def close(self) -> None:
        """Clean up environment resources."""
