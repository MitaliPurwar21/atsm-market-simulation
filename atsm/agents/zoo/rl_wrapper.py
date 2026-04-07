"""RL-enhanced zoo agent wrapper (v2).

Wraps any rule-based zoo agent with a small PPO policy network that learns
to generate orders from the 155-dim zoo observation. The RL policy replaces
the rule-based _compute_orders() while keeping all the shared infrastructure
(inventory tracking, order management, observation parsing) from BaseZooAgent.

Architecture per PLAN Part 4, lines 344-378:
    - 2-layer MLP (feedforward, no LSTM — zoo agents are simpler than student)
    - Action space: 3 outputs
        action_type: {DO_NOTHING=0, BUY=1, SELL=2} (discrete)
        price_offset: continuous, tanh-squashed to [-5, 5] ticks from mid
        size_fraction: continuous, sigmoid-squashed to [0.1, 1.0] of base size
    - Log-prob includes tanh/sigmoid change-of-variables correction
    - Observation: 155-dim zoo observation
    - Buy orders: mid - |offset| * tick (always below mid for limit orders)
    - Sell orders: mid + |offset| * tick (always above mid for limit orders)

Training: one agent type at a time, all others frozen as rule-based.
Convergence: type-specific criteria from constants.py.

Source: PLAN Part 3-4, Phase 3
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch.distributions import Categorical, Normal

from atsm.agents.base import BaseZooAgent
from atsm.core.types import (
    AgentConfig,
    AgentID,
    AgentType,
    AssetID,
    Order,
    OrderSide,
    ZOO_OBS_DIM,
)

logger = logging.getLogger(__name__)

# RL zoo action space
ZOO_ACTION_TYPES: int = 3  # DO_NOTHING, BUY, SELL
ZOO_CONTINUOUS_DIM: int = 2  # price_offset, size_fraction

# Numerical floor for log(1 - tanh^2) to avoid log(0)
_SQUASH_EPS: float = 1e-6


class ZooRLNetwork(nn.Module):
    """Small PPO actor-critic network for zoo agents.

    Two-layer MLP with separate heads for:
        - action_type logits (3-way categorical)
        - price_offset mean (continuous, tanh-squashed to [-5, 5] ticks)
        - size_fraction mean (continuous, sigmoid-squashed to [0.1, 1.0])
        - value estimate (critic)

    Log-prob computation includes the change-of-variables correction for
    tanh and sigmoid squashing, ensuring correct PPO importance ratios.

    Attributes:
        obs_dim: Input observation dimension (155).
        hidden_dim: Hidden layer size.
    """

    def __init__(
        self,
        obs_dim: int = ZOO_OBS_DIM,
        hidden_dim: int = 128,
        action_types: int = ZOO_ACTION_TYPES,
    ) -> None:
        """Initialize the zoo RL network.

        Args:
            obs_dim: Observation dimension.
            hidden_dim: Hidden layer width.
            action_types: Number of discrete action types (3 for standard
                agents, 6 for manipulator which adds SPOOF_BUY, SPOOF_SELL,
                CANCEL_ALL).
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.action_types = action_types

        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Discrete head: action type
        self.action_type_head = nn.Linear(hidden_dim, action_types)

        # Continuous heads: price offset and size fraction
        self.price_offset_mean = nn.Linear(hidden_dim, 1)
        self.size_fraction_mean = nn.Linear(hidden_dim, 1)

        # Learnable log-std for continuous actions
        self.price_offset_log_std = nn.Parameter(torch.zeros(1))
        self.size_fraction_log_std = nn.Parameter(torch.zeros(1) - 1.0)

        # Value head (critic)
        self.value_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with orthogonal initialization."""
        for module in [self.backbone, self.action_type_head,
                       self.price_offset_mean, self.size_fraction_mean]:
            if isinstance(module, nn.Sequential):
                for layer in module:
                    if isinstance(layer, nn.Linear):
                        nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                        nn.init.zeros_(layer.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through backbone and all heads.

        Args:
            obs: Observation tensor of shape (batch, obs_dim).

        Returns:
            Tuple of (action_type_logits, price_offset_mean,
            size_fraction_mean, value).
        """
        features = self.backbone(obs)
        action_logits = self.action_type_head(features)
        price_mean = self.price_offset_mean(features)
        size_mean = self.size_fraction_mean(features)
        value = self.value_head(features)
        return action_logits, price_mean, size_mean, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        lstm_state: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        """Sample or evaluate actions with squashing correction.

        The continuous actions are squashed through tanh (price) and sigmoid
        (size). The log-prob includes the change-of-variables Jacobian
        correction so PPO importance ratios are computed correctly.

        Actions stored in the buffer are POST-squash (the actual values
        used by the environment), and log-probs account for the squashing.

        Args:
            obs: Observation tensor (batch, obs_dim).
            action: If provided, evaluate log_prob of these POST-squash
                actions. Shape (batch, 3) = [type, squashed_price, squashed_size].
            lstm_state: Unused — included for PPOAgent compatibility.

        Returns:
            Tuple of (action, log_prob, entropy, value, None).
            action shape: (batch, 3) = [action_type, squashed_price, squashed_size].
            Fifth element is None (no LSTM state) for PPOAgent compatibility.
        """
        logits, price_mean, size_mean, value = self(obs)

        # Discrete: action type
        type_dist = Categorical(logits=logits)

        # Continuous: raw (pre-squash) distributions
        price_std = self.price_offset_log_std.exp().expand_as(price_mean)
        price_dist = Normal(price_mean, price_std)
        size_std = self.size_fraction_log_std.exp().expand_as(size_mean)
        size_dist = Normal(size_mean, size_std)

        if action is None:
            # Sample raw, then squash
            type_action = type_dist.sample()
            raw_price = price_dist.sample()
            raw_size = size_dist.sample()

            # Squash: tanh for price offset, sigmoid for size fraction
            squashed_price = torch.tanh(raw_price)  # [-1, 1]
            squashed_size = torch.sigmoid(raw_size)  # [0, 1]

            action = torch.cat([
                type_action.unsqueeze(-1).float(),
                squashed_price,
                squashed_size,
            ], dim=-1)
        else:
            type_action = action[:, 0].long()
            squashed_price = action[:, 1:2]
            squashed_size = action[:, 2:3]

            # Invert squashing to get raw values for log_prob
            raw_price = torch.atanh(squashed_price.clamp(-0.999, 0.999))
            raw_size = torch.log(squashed_size.clamp(0.001, 0.999)
                                 / (1 - squashed_size.clamp(0.001, 0.999)))

        # Log-prob with change-of-variables correction
        # For tanh: log_prob_squashed = log_prob_raw - log(1 - tanh^2)
        # For sigmoid: log_prob_squashed = log_prob_raw - log(sigmoid * (1 - sigmoid))
        price_log_prob = (
            price_dist.log_prob(raw_price).squeeze(-1)
            - torch.log(1.0 - squashed_price.pow(2) + _SQUASH_EPS).squeeze(-1)
        )
        size_log_prob = (
            size_dist.log_prob(raw_size).squeeze(-1)
            - torch.log(squashed_size * (1.0 - squashed_size) + _SQUASH_EPS).squeeze(-1)
        )

        log_prob = (
            type_dist.log_prob(type_action)
            + price_log_prob
            + size_log_prob
        )

        entropy = (
            type_dist.entropy()
            + price_dist.entropy().squeeze(-1)
            + size_dist.entropy().squeeze(-1)
        )

        return action, log_prob, entropy, value.squeeze(-1), None

    def get_value(self, obs: torch.Tensor, *args: Any) -> torch.Tensor:
        """Get value estimate only (no action sampling).

        Args:
            obs: Observation tensor (batch, obs_dim).
            *args: Ignored (for LSTM state compatibility).

        Returns:
            Value tensor of shape (batch,).
        """
        features = self.backbone(obs)
        return self.value_head(features).squeeze(-1)


class RLZooAgent(BaseZooAgent):
    """RL-enhanced zoo agent (v2).

    Wraps a rule-based zoo agent's infrastructure with a learned PPO policy.
    The RL network outputs action_type (buy/sell/nothing), price offset,
    and size fraction.

    Price logic:
        BUY:  price = mid - |offset| * 5.0 * tick_size  (below mid)
        SELL: price = mid + |offset| * 5.0 * tick_size  (above mid)
    This ensures limit orders are placed on the correct side of the spread.

    Attributes:
        network: ZooRLNetwork for action selection.
        device: Torch device.
        _base_order_size: Base size for order generation.
    """

    def __init__(
        self,
        agent_id: AgentID,
        agent_type: AgentType,
        config: AgentConfig,
        seed: int = 42,
        asset_id: AssetID = 0,
        tick_size: float = 0.01,
        episode_length: int = 1000,
        network: ZooRLNetwork | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Initialize the RL zoo agent.

        Args:
            agent_id: Unique identifier.
            agent_type: Agent type enum.
            config: Agent configuration.
            seed: Random seed.
            asset_id: Which asset to trade.
            tick_size: Minimum price increment.
            episode_length: Episode length.
            network: Pre-trained RL network. If None, creates a new one.
            device: Torch device.
        """
        super().__init__(
            agent_id=agent_id,
            agent_type=agent_type,
            config=config,
            seed=seed,
            asset_id=asset_id,
            tick_size=tick_size,
            episode_length=episode_length,
        )

        if device is not None:
            self.device = device
        elif network is not None:
            # Infer device from the network's parameters
            self.device = next(network.parameters()).device
        else:
            self.device = torch.device("cpu")
        self.network = network or ZooRLNetwork().to(self.device)
        self._base_order_size: float = 10.0

        # For PPO training: store last action info
        self._last_obs: NDArray[np.float64] | None = None
        self._last_action: torch.Tensor | None = None
        self._last_log_prob: float = 0.0
        self._last_value: float = 0.0

    def _compute_orders(self) -> list[Order]:
        """Use RL network to generate orders.

        The network outputs POST-squash actions:
            action_type: 0=nothing, 1=buy, 2=sell
            squashed_price: tanh output in [-1, 1], scaled to [-5, 5] ticks
            squashed_size: sigmoid output in [0, 1], scaled to [0.1, 1.0]

        Buy orders are placed BELOW mid, sell orders ABOVE mid.

        Returns:
            List of 0 or 1 orders.
        """
        if self._state is None:
            return []

        obs_tensor = torch.tensor(
            self._state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            action, log_prob, _, value, _ = self.network.get_action_and_value(obs_tensor)

        self._last_obs = self._state.copy()
        self._last_action = action
        self._last_log_prob = float(log_prob.item())
        self._last_value = float(value.item())

        # Decode POST-squash action
        action_np = action.cpu().numpy().squeeze(0)
        action_type = int(action_np[0])
        squashed_price = float(action_np[1])  # tanh output, [-1, 1]
        squashed_size = float(action_np[2])   # sigmoid output, [0, 1]

        # Scale continuous actions
        price_ticks = abs(squashed_price) * 5.0  # [0, 5] ticks from mid
        size_fraction = max(0.1, min(1.0, squashed_size))

        mid = self._get_mid()

        if action_type == 0:
            return []  # DO_NOTHING

        if action_type == 1:  # BUY — place below mid
            price = mid - price_ticks * self.tick_size
            price = max(price, self.tick_size)
            size = self._base_order_size * size_fraction
            return [self._make_limit_order(OrderSide.BUY, price, size)]

        if action_type == 2:  # SELL — place above mid
            price = mid + price_ticks * self.tick_size
            price = max(price, self.tick_size)
            size = self._base_order_size * size_fraction
            return [self._make_limit_order(OrderSide.SELL, price, size)]

        # Extended manipulator actions (types 3-5): no real orders emitted
        # SPOOF_BUY (3), SPOOF_SELL (4), CANCEL_ALL (5) are handled by
        # the simulator which tracks spoof counts; the agent emits no
        # actual orders for these actions.
        return []

    def _on_reset(self) -> None:
        """Reset RL-specific state."""
        self._last_obs = None
        self._last_action = None
        self._last_log_prob = 0.0
        self._last_value = 0.0
