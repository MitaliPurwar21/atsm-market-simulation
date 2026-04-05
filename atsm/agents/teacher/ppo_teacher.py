"""PPO teacher network with hybrid discrete/continuous action space.

Architecture per PLAN Part 6, lines 547-553:
    Shared backbone: MLP(200 -> 256 -> 256, GELU)
    Discrete head: 8 independent Categorical distributions
    Continuous head: 19-dim Gaussian (learned mean + log_std)
    Value head: Linear(256, 1)
    Combined log_prob = sum(discrete_log_probs) + sum(continuous_log_probs)

Discrete actions (8):
    Agent counts: market_maker(11), momentum(11), mean_reversion(11),
        manipulator(6), noise(11), institutional(4)
    Regime: Categorical(3)
    Shock count: Categorical(6)

Continuous actions (19):
    Aggressiveness (6), correlation upper triangle (10),
    fee rate (1), shock magnitude (1), volatility scale (1)

Source: PLAN Part 6, lines 520-553
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from atsm.core.types import TEACHER_CONTINUOUS_DIM, TEACHER_DISCRETE_DIMS


class PPOTeacherNetwork(nn.Module):
    """Teacher network with hybrid discrete/continuous action space.

    Uses separate distribution heads for discrete and continuous actions,
    with a shared backbone. The combined log_prob enables standard PPO
    ratio computation.

    Attributes:
        discrete_dims: List of category counts for each discrete action.
        continuous_dim: Number of continuous action dimensions.
    """

    def __init__(
        self,
        obs_dim: int = 200,
        hidden_dim: int = 256,
        discrete_dims: list[int] | None = None,
        continuous_dim: int = TEACHER_CONTINUOUS_DIM,
    ) -> None:
        """Initialize the teacher network.

        Args:
            obs_dim: Observation dimension (200).
            hidden_dim: Hidden layer size (256).
            discrete_dims: Category counts per discrete action.
                Default: [11, 11, 11, 6, 11, 4, 3, 6]
            continuous_dim: Number of continuous outputs (19).
        """
        super().__init__()
        self.discrete_dims = discrete_dims or list(TEACHER_DISCRETE_DIMS)
        self.continuous_dim = continuous_dim
        self.total_discrete_logits = sum(self.discrete_dims)

        # Shared backbone: MLP(200 -> 256 -> 256, GELU)
        # Source: PLAN Part 6, line 548
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # Discrete head: one big linear layer, split per action
        # Source: PLAN Part 6, line 549
        self.discrete_head = nn.Linear(hidden_dim, self.total_discrete_logits)

        # Continuous head: separate mean and log_std
        # Source: PLAN Part 6, line 550
        self.continuous_mean = nn.Linear(hidden_dim, continuous_dim)
        self.continuous_log_std = nn.Linear(hidden_dim, continuous_dim)

        # Value head: scalar V(s)
        # Source: PLAN Part 6, line 551
        self.value_head = nn.Linear(hidden_dim, 1)

        # Orthogonal initialization
        # Backbone: gain=sqrt(2) for hidden layers (standard for Tanh/GELU)
        for layer in self.backbone:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        # Policy heads: gain=0.01 for near-uniform initial distributions
        for head in [self.discrete_head, self.continuous_mean, self.continuous_log_std]:
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.constant_(head.bias, 0.0)
        # Value head: gain=1.0 (standard for critic)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.constant_(self.value_head.bias, 0.0)

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through backbone and all heads.

        Args:
            obs: Teacher observation, shape (batch, 200).

        Returns:
            Tuple of (discrete_logits, continuous_mean, value):
                discrete_logits: shape (batch, sum_of_K)
                continuous_mean: shape (batch, 19)
                value: shape (batch, 1)
        """
        features = self.backbone(obs)
        discrete_logits = self.discrete_head(features)
        cont_mean = self.continuous_mean(features)
        value = self.value_head(features)
        return discrete_logits, cont_mean, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,  # action (27-dim: 8 discrete + 19 continuous)
        torch.Tensor,  # combined log_prob
        torch.Tensor,  # combined entropy
        torch.Tensor,  # value
        tuple[torch.Tensor, torch.Tensor] | None,  # lstm_state (None)
    ]:
        """PPO-compatible interface for the teacher.

        If action is None, samples new actions from the policy.
        If action is provided, computes log_prob for those actions.

        Args:
            obs: Teacher observation, shape (batch, 200).
            lstm_state: Ignored (teacher has no LSTM).
            action: If provided, shape (batch, 27). First 8 dims are discrete
                actions (as floats), last 19 are continuous actions.

        Returns:
            Tuple of (action, log_prob, entropy, value, None).

        Source: PLAN Part 6, lines 551-553
        """
        features = self.backbone(obs)
        all_logits = self.discrete_head(features)
        cont_mean = self.continuous_mean(features)
        cont_log_std = self.continuous_log_std(features)
        value = self.value_head(features)

        # Clamp log_std for numerical stability
        cont_log_std = torch.clamp(cont_log_std, min=-5.0, max=2.0)
        cont_std = torch.exp(cont_log_std)

        # --- Discrete actions ---
        discrete_log_probs = []
        discrete_entropies = []
        discrete_actions = []

        offset = 0
        for i, K in enumerate(self.discrete_dims):
            logits_i = all_logits[:, offset : offset + K]
            dist_i = Categorical(logits=logits_i)

            if action is None:
                a_i = dist_i.sample()
            else:
                a_i = action[:, i].long()

            discrete_log_probs.append(dist_i.log_prob(a_i))
            discrete_entropies.append(dist_i.entropy())
            discrete_actions.append(a_i.float())
            offset += K

        # --- Continuous actions ---
        cont_dist = Normal(cont_mean, cont_std)

        if action is None:
            cont_action_raw = cont_dist.sample()
            # Compute log_prob BEFORE clamping to avoid biasing PPO ratio
            cont_log_prob = cont_dist.log_prob(cont_action_raw).sum(dim=-1)
            # Clamp for environment use only
            cont_action = torch.clamp(cont_action_raw, -1.0, 1.0)
        else:
            cont_action = action[:, len(self.discrete_dims) :]
            cont_log_prob = cont_dist.log_prob(cont_action).sum(dim=-1)
        cont_entropy = cont_dist.entropy().sum(dim=-1)

        # --- Combine ---
        # Combined log_prob = sum(discrete_log_probs) + continuous_log_prob
        # Source: PLAN Part 6, line 552
        total_log_prob = torch.stack(discrete_log_probs, dim=-1).sum(dim=-1)
        total_log_prob = total_log_prob + cont_log_prob

        total_entropy = torch.stack(discrete_entropies, dim=-1).sum(dim=-1)
        total_entropy = total_entropy + cont_entropy

        # Assemble full action vector: [8 discrete, 19 continuous]
        full_action = torch.cat(
            [torch.stack(discrete_actions, dim=-1), cont_action], dim=-1
        )

        return full_action, total_log_prob, total_entropy, value, None

    def get_value(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Get value estimate only.

        Args:
            obs: Teacher observation.
            lstm_state: Ignored.

        Returns:
            Value tensor shape (batch, 1).
        """
        features = self.backbone(obs)
        value: torch.Tensor = self.value_head(features)
        return value

    def get_discrete_entropy(self, obs: torch.Tensor) -> float:
        """Compute Shannon entropy of discrete action distributions.

        Used for collapse detection: if entropy drops below 0.5 for
        100 consecutive iterations, the teacher's exploration has
        collapsed to a degenerate policy.

        Source: PLAN Part 6, lines 605-607

        Args:
            obs: Teacher observation, shape (batch, 200).

        Returns:
            Mean Shannon entropy across all discrete heads.
        """
        with torch.no_grad():
            features = self.backbone(obs)
            all_logits = self.discrete_head(features)

        total_entropy = 0.0
        offset = 0
        for K in self.discrete_dims:
            logits_i = all_logits[:, offset : offset + K]
            dist_i = Categorical(logits=logits_i)
            total_entropy += dist_i.entropy().mean().item()
            offset += K

        return total_entropy / len(self.discrete_dims)
