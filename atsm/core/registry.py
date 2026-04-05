"""Agent registry pattern for dynamic agent creation.

Provides a decorator-based registration system so that agent classes can be
looked up by name at runtime. This decouples the environment and teacher from
specific agent implementations.

Usage:
    @register_agent("market_maker")
    class MarketMakerAgent(BaseAgent):
        ...

    agent = create_agent("market_maker", agent_id=0, config=config, seed=42)
    population = create_population(agent_configs, base_seed=42)

Source: PLAN Part 4, lines 249-252
"""

from __future__ import annotations

import logging
from typing import Any

from atsm.core.interfaces import BaseAgent
from atsm.core.types import AgentConfig, AgentID, AgentType

logger = logging.getLogger(__name__)

# Global registry mapping agent name strings to their classes.
_AGENT_REGISTRY: dict[str, type[BaseAgent]] = {}


def register_agent(name: str) -> Any:
    """Decorator that registers an agent class under the given name.

    Args:
        name: The string identifier for this agent type. Must match one of
            the AgentType enum values (e.g., "market_maker", "momentum").

    Returns:
        The original class, unmodified.

    Raises:
        ValueError: If an agent with the same name is already registered.

    Example:
        @register_agent("noise")
        class NoiseTrader(BaseAgent):
            ...
    """

    def decorator(cls: type[BaseAgent]) -> type[BaseAgent]:
        if name in _AGENT_REGISTRY:
            raise ValueError(
                f"Agent '{name}' is already registered to {_AGENT_REGISTRY[name].__name__}. "
                f"Cannot register {cls.__name__} with the same name."
            )
        _AGENT_REGISTRY[name] = cls
        logger.debug("Registered agent '%s' -> %s", name, cls.__name__)
        return cls

    return decorator


def create_agent(
    name: str,
    agent_id: AgentID,
    config: AgentConfig,
    seed: int = 42,
) -> BaseAgent:
    """Factory function to create an agent by its registered name.

    Args:
        name: Registered name of the agent type (e.g., "market_maker").
        agent_id: Unique identifier for this agent instance.
        config: Agent configuration (type, count, aggressiveness, params).
        seed: Random seed for this agent's per-agent RNG.

    Returns:
        An instantiated agent of the requested type.

    Raises:
        KeyError: If no agent is registered under the given name.

    Source: PLAN Part 4, line 251
    """
    if name not in _AGENT_REGISTRY:
        available = ", ".join(sorted(_AGENT_REGISTRY.keys()))
        raise KeyError(
            f"No agent registered under name '{name}'. "
            f"Available agents: [{available}]"
        )
    cls = _AGENT_REGISTRY[name]
    return cls(
        agent_id=agent_id,
        agent_type=config.agent_type,
        config=config,
        seed=seed,
    )


def create_population(
    agent_configs: list[AgentConfig],
    base_seed: int = 42,
) -> list[BaseAgent]:
    """Build a full agent population from a list of agent configurations.

    Creates `config.count` instances for each AgentConfig, assigning
    sequential agent IDs and deterministic per-agent seeds derived from
    the base seed.

    Args:
        agent_configs: List of AgentConfig, one per agent type.
        base_seed: Base random seed. Each agent gets base_seed + agent_id.

    Returns:
        List of all instantiated agents, ordered by type then instance.

    Source: PLAN Part 4, line 252
    """
    agents: list[BaseAgent] = []
    agent_id_counter = 0

    for config in agent_configs:
        name = config.agent_type.value
        for _ in range(config.count):
            seed = base_seed + agent_id_counter
            agent = create_agent(
                name=name,
                agent_id=agent_id_counter,
                config=config,
                seed=seed,
            )
            agents.append(agent)
            agent_id_counter += 1

    logger.info(
        "Created population of %d agents from %d configs",
        len(agents),
        len(agent_configs),
    )
    return agents


def get_registered_agents() -> dict[str, type[BaseAgent]]:
    """Return a copy of the current agent registry.

    Returns:
        Dict mapping registered names to agent classes.
    """
    return dict(_AGENT_REGISTRY)


def is_registered(name: str) -> bool:
    """Check whether an agent name is registered.

    Args:
        name: The agent name to check.

    Returns:
        True if the name is in the registry.
    """
    return name in _AGENT_REGISTRY


def clear_registry() -> None:
    """Clear all registered agents. Intended for testing only."""
    _AGENT_REGISTRY.clear()
