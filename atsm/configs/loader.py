"""YAML config loader: maps YAML files to ExperimentConfig dataclasses.

Loads experiment configurations from YAML files, validates them,
and constructs the full ExperimentConfig hierarchy.

Source: PLAN Part 14, Step 36
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dataclasses import fields as dataclass_fields

from atsm.core.types import (
    AgentConfig,
    AgentType,
    EvalConfig,
    ExperimentConfig,
    InstitutionalParams,
    ManipulatorParams,
    MarketConfig,
    MarketMakerParams,
    MeanReversionParams,
    MomentumParams,
    NoiseParams,
    PPOConfig,
    RegimeConfig,
    StudentConfig,
    TeacherConfig,
    TeacherType,
    TrainingConfig,
)

logger = logging.getLogger(__name__)

# Map string agent type names to enums
_AGENT_TYPE_MAP: dict[str, AgentType] = {
    "market_maker": AgentType.MARKET_MAKER,
    "momentum": AgentType.MOMENTUM,
    "mean_reversion": AgentType.MEAN_REVERSION,
    "manipulator": AgentType.MANIPULATOR,
    "noise": AgentType.NOISE,
    "institutional": AgentType.INSTITUTIONAL,
}

_AGENT_PARAMS_MAP: dict[AgentType, type] = {
    AgentType.MARKET_MAKER: MarketMakerParams,
    AgentType.MOMENTUM: MomentumParams,
    AgentType.MEAN_REVERSION: MeanReversionParams,
    AgentType.MANIPULATOR: ManipulatorParams,
    AgentType.NOISE: NoiseParams,
    AgentType.INSTITUTIONAL: InstitutionalParams,
}

_TEACHER_TYPE_MAP: dict[str, TeacherType] = {
    "ppo": TeacherType.PPO,
    "bayesian": TeacherType.BAYESIAN,
    "random": TeacherType.RANDOM,
    "none": TeacherType.NONE,
}


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Fully constructed ExperimentConfig.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required fields are missing or invalid.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    if raw is None:
        raise ValueError(f"Config file is empty: {path}")

    logger.info("Loading config from %s", path)
    return _build_experiment_config(raw)


def _build_experiment_config(raw: dict[str, Any]) -> ExperimentConfig:
    """Build ExperimentConfig from raw YAML dict.

    Args:
        raw: Parsed YAML dictionary.

    Returns:
        ExperimentConfig with all sub-configs populated.
    """
    market = _build_market_config(raw.get("market", {}))
    student = _build_student_config(raw.get("student", {}))
    teacher = _build_teacher_config(raw.get("teacher", {}))
    agents = _build_agent_configs(raw.get("agents", []))
    ppo = _build_ppo_config(raw.get("ppo", {}))
    training = _build_training_config(raw.get("training", {}))
    evaluation = _build_eval_config(raw.get("evaluation", {}))

    return ExperimentConfig(
        name=raw.get("name", "atsm-default"),
        seed=raw.get("seed", 42),
        wandb_project=raw.get("wandb_project", "atsm"),
        wandb_entity=raw.get("wandb_entity", ""),
        tags=raw.get("tags", []),
        market=market,
        student=student,
        teacher=teacher,
        agents=agents,
        ppo=ppo,
        training=training,
        evaluation=evaluation,
    )


def _build_market_config(raw: dict[str, Any]) -> MarketConfig:
    """Build MarketConfig from YAML dict."""
    kwargs: dict[str, Any] = {}
    for key in [
        "num_assets", "episode_length", "tick_size", "fee_rate",
        "initial_prices", "initial_cash", "drifts", "volatilities",
    ]:
        if key in raw:
            kwargs[key] = raw[key]

    if "correlation_matrix" in raw:
        kwargs["correlation_matrix"] = np.array(
            raw["correlation_matrix"], dtype=np.float64
        )

    if "regime" in raw:
        regime_raw = raw["regime"]
        regime_kwargs: dict[str, Any] = {}
        if "initial" in regime_raw:
            from atsm.core.types import Regime
            regime_kwargs["initial"] = Regime[regime_raw["initial"].upper()]
        if "transition_probs" in regime_raw:
            regime_kwargs["transition_probs"] = np.array(
                regime_raw["transition_probs"], dtype=np.float64
            )
        kwargs["regime"] = RegimeConfig(**regime_kwargs)

    return MarketConfig(**kwargs)


def _filter_known_fields(raw: dict[str, Any], cls: type) -> dict[str, Any]:
    """Filter dict to only keys that are valid dataclass fields.

    Args:
        raw: Raw YAML dictionary.
        cls: Target dataclass type.

    Returns:
        Filtered dict with only known fields.
    """
    known = {f.name for f in dataclass_fields(cls)}
    unknown = set(raw.keys()) - known
    if unknown:
        logger.warning("Unknown config keys for %s (ignored): %s", cls.__name__, unknown)
    return {k: v for k, v in raw.items() if k in known}


def _build_student_config(raw: dict[str, Any]) -> StudentConfig:
    """Build StudentConfig from YAML dict."""
    return StudentConfig(**_filter_known_fields(raw, StudentConfig))


def _build_teacher_config(raw: dict[str, Any]) -> TeacherConfig:
    """Build TeacherConfig from YAML dict."""
    kwargs = dict(raw)
    if "type" in kwargs:
        kwargs["type"] = _TEACHER_TYPE_MAP.get(kwargs["type"], TeacherType.PPO)
    return TeacherConfig(**_filter_known_fields(kwargs, TeacherConfig))


def _build_agent_configs(raw: list[dict[str, Any]]) -> list[AgentConfig]:
    """Build list of AgentConfig from YAML list."""
    configs: list[AgentConfig] = []
    for entry in raw:
        agent_type_str = entry.get("agent_type", "noise")
        agent_type = _AGENT_TYPE_MAP.get(agent_type_str, AgentType.NOISE)

        params_cls = _AGENT_PARAMS_MAP[agent_type]
        params_raw = entry.get("params", {})
        params = params_cls(**params_raw)

        configs.append(AgentConfig(
            agent_type=agent_type,
            count=entry.get("count", 1),
            rl_enabled=entry.get("rl_enabled", False),
            aggressiveness=entry.get("aggressiveness", 1.0),
            params=params,
        ))
    return configs


def _build_ppo_config(raw: dict[str, Any]) -> PPOConfig:
    """Build PPOConfig from YAML dict."""
    return PPOConfig(**_filter_known_fields(raw, PPOConfig))


def _build_training_config(raw: dict[str, Any]) -> TrainingConfig:
    """Build TrainingConfig from YAML dict."""
    return TrainingConfig(**_filter_known_fields(raw, TrainingConfig))


def _build_eval_config(raw: dict[str, Any]) -> EvalConfig:
    """Build EvalConfig from YAML dict."""
    return EvalConfig(**_filter_known_fields(raw, EvalConfig))
