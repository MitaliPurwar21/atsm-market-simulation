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
from dataclasses import replace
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


def ensure_market_makers(
    agent_configs: list[AgentConfig], num_assets: int
) -> list[AgentConfig]:
    """Raise the market maker count to at least one per asset.

    An empty population stays empty.

    Args:
        agent_configs: Requested agent population.
        num_assets: Number of assets that need a market maker.

    Returns:
        New list with at least num_assets market makers.
    """
    if not agent_configs:
        return []
    configs = list(agent_configs)
    missing = num_assets - sum(
        c.count for c in configs if c.agent_type == AgentType.MARKET_MAKER
    )
    if missing <= 0:
        return configs
    for i, config in enumerate(configs):
        if config.agent_type == AgentType.MARKET_MAKER:
            configs[i] = replace(config, count=config.count + missing)
            return configs
    maker = AgentConfig(agent_type=AgentType.MARKET_MAKER, count=missing)
    return [maker, *configs]


def create_population(
    agent_configs: list[AgentConfig],
    base_seed: int = 42,
    trained_networks: dict | None = None,
    num_assets: int = 5,
) -> list[BaseAgent]:
    """Build a full agent population from a list of agent configurations.

    Creates `config.count` instances for each AgentConfig, assigning
    sequential agent IDs and deterministic per-agent seeds derived from
    the base seed. When rl_enabled=True and a trained network is available,
    creates an RLZooAgent (v2) instead of the rule-based version (v1).

    Args:
        agent_configs: List of AgentConfig, one per agent type.
        base_seed: Base random seed. Each agent gets base_seed + agent_id.
        trained_networks: Optional dict mapping AgentType to trained
            ZooRLNetwork instances. If provided and rl_enabled=True for
            a config, the RL wrapper is used instead of the rule-based agent.

    Returns:
        List of all instantiated agents, ordered by type then instance.

    Source: PLAN Part 4, line 252
    """
    agents: list[BaseAgent] = []
    agent_id_counter = 0
    market_makers = 0

    for config in agent_configs:
        name = config.agent_type.value
        # Use RL if a trained network exists for this type — the checkpoint
        # is the signal, regardless of the rl_enabled flag (which may not be
        # set on teacher-generated AgentConfigs).
        use_rl = (
            trained_networks is not None
            and config.agent_type in trained_networks
        )

        for instance_idx in range(config.count):
            seed = base_seed + agent_id_counter
            # Round-robin asset assignment. Market makers have their own count,
            # so that the first num_assets of them cover every asset.
            if config.agent_type == AgentType.MARKET_MAKER:
                asset_id = market_makers % num_assets
                market_makers += 1
            else:
                asset_id = agent_id_counter % num_assets

            if use_rl:
                from atsm.agents.zoo.rl_wrapper import RLZooAgent

                agent = RLZooAgent(
                    agent_id=agent_id_counter,
                    agent_type=config.agent_type,
                    config=config,
                    seed=seed,
                    asset_id=asset_id,
                    network=trained_networks[config.agent_type],  # type: ignore[index]
                )
                logger.debug(
                    "Created RL agent %s (id=%d, asset=%d)",
                    name, agent_id_counter, asset_id,
                )
            else:
                agent = create_agent(
                    name=name,
                    agent_id=agent_id_counter,
                    config=config,
                    seed=seed,
                )
                # Set asset_id for rule-based agents too
                if hasattr(agent, "asset_id"):
                    agent.asset_id = asset_id

            agents.append(agent)
            agent_id_counter += 1

    rl_count = sum(1 for a in agents if hasattr(a, 'network'))
    rule_count = len(agents) - rl_count
    logger.info(
        "Created population of %d agents (%d RL, %d rule-based) from %d configs",
        len(agents), rl_count, rule_count, len(agent_configs),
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
