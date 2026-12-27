"""Asset-Temporal Transformer + LSTM student network.

Architecture per PLAN Part 5, lines 385-416:
    Input: 769 floats -> split into 5 per-asset blocks (148) + 1 global block (29)
    Each block: Linear -> LayerNorm -> GELU -> 128-dim token
    Transformer: 3 layers, 4 heads, pre-norm, no positional encoding
    LSTM: CLS token output through LSTM cell (128-dim hidden state)
    Policy head: Linear(128, 256) -> GELU -> Linear(256, 6) -> Softmax
    Value head: Linear(128, 256) -> GELU -> Linear(256, 1)

Total parameters: ~850K
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from atsm.core.types import (
    PER_ASSET_DIM,
    PER_ASSET_L2_BOOK,
    PER_ASSET_PRICE_HISTORY,
    PER_ASSET_RETURNS,
    PER_ASSET_VOLUME_HISTORY,
    StudentConfig,
)


def _signed_log(x: torch.Tensor) -> torch.Tensor:
    """Compress large magnitudes while keeping the sign."""
    return torch.sign(x) * torch.log1p(x.abs())


# Positions of the portfolio value and the cash share in the global features.
PORTFOLIO_FEATURES = (15, 16)


def normalize_observation(obs: torch.Tensor, num_assets: int = 5) -> torch.Tensor:
    """Bring all observation features to a comparable scale.

    Raw features range from returns of about 0.001 to book depths above 1,000.
    Prices are expressed relative to the asset's latest mid-price, volumes are
    log-compressed and returns are scaled up. The transformation is fixed, so
    it is identical in training and evaluation.

    Args:
        obs: Raw observations, shape (batch, 769).
        num_assets: Number of tradeable assets.

    Returns:
        Normalized observations of the same shape.
    """
    split = num_assets * PER_ASSET_DIM
    assets = obs[:, :split].reshape(-1, num_assets, PER_ASSET_DIM)
    book, prices, volumes, returns = assets.split(
        [
            PER_ASSET_L2_BOOK,
            PER_ASSET_PRICE_HISTORY,
            PER_ASSET_VOLUME_HISTORY,
            PER_ASSET_RETURNS,
        ],
        dim=-1,
    )
    mid = prices[..., -1:].clamp(min=1e-6)

    def relative(price: torch.Tensor) -> torch.Tensor:
        return ((price / mid - 1.0) * 20.0).clamp(-5.0, 5.0)

    book_prices = book[..., 0::2]
    # Empty book levels have price zero; map them to "at the mid-price".
    book_prices = torch.where(
        book_prices > 0, relative(book_prices), torch.zeros_like(book_prices)
    )
    book_volumes = torch.log1p(book[..., 1::2].clamp(min=0.0)) / 3.0
    normalized_assets = torch.cat(
        [
            torch.stack([book_prices, book_volumes], dim=-1).flatten(-2),
            relative(prices),
            torch.log1p(volumes.clamp(min=0.0)) / 3.0,
            (returns * 100.0).clamp(-5.0, 5.0),
        ],
        dim=-1,
    ).reshape(-1, split)

    # Global features, see MultiAssetMarketEnv._build_global_observation
    g = obs[:, split:]
    normalized_global = torch.cat(
        [
            g[:, :4],  # episode progress, regime
            g[:, 4:5] * 1000.0,  # fee rate
            g[:, 5:15],  # correlations
            ((g[:, 15:16] - 1.0) * 20.0).clamp(-5.0, 5.0),  # portfolio value
            g[:, 16:17],  # cash fraction
            _signed_log(g[:, 17:22]),  # spreads
            (g[:, 22:23] * 100.0).clamp(-5.0, 5.0),  # volatility
            _signed_log(g[:, 23:25]) / 5.0,  # book depth
            _signed_log(g[:, 25:]),  # opponent features
        ],
        dim=1,
    )
    return torch.cat([normalized_assets, normalized_global], dim=1)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with multi-head self-attention.

    Pre-norm variant: LayerNorm is applied BEFORE attention and FFN,
    not after. This is more stable for training.

    Source: PLAN Part 5, lines 394-402
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dim_ff: int = 512,
        dropout: float = 0.1,
    ) -> None:
        """Initialize a Transformer block.

        Args:
            d_model: Model dimension (128).
            n_heads: Number of attention heads (4, giving 32-dim per head).
            dim_ff: Feed-forward hidden dimension (512).
            dropout: Dropout rate.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with pre-norm residual connections.

        Args:
            x: Input tensor shape (batch, num_tokens, d_model).

        Returns:
            Output tensor same shape as input.
        """
        # Pre-norm self-attention with residual
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out

        # Pre-norm FFN with residual
        x = x + self.ffn(self.norm2(x))
        return x


class AssetTemporalTransformer(nn.Module):
    """Full student network: Transformer + LSTM with policy and value heads.

    Processes multi-asset market observations through:
    1. Per-asset tokenization (5 x 148-dim -> 5 x 128-dim tokens)
    2. Global CLS token (29-dim -> 128-dim)
    3. Transformer encoder (cross-asset attention, 3 layers)
    4. LSTM temporal memory (on CLS token output)
    5. Dual output heads (policy + value)

    Source: PLAN Part 5, lines 385-416
    """

    def __init__(
        self,
        num_assets: int = 5,
        per_asset_dim: int = 148,
        global_dim: int = 29,  # 25 global + 4 opponent, fed as CLS token
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dim_ff: int = 512,
        lstm_hidden: int = 128,
        action_dim: int = 6,
        dropout: float = 0.1,
        normalize_observations: bool = True,
        observe_portfolio: bool = True,
    ) -> None:
        """Initialize the student network.

        Args:
            num_assets: Number of tradeable assets (5).
            per_asset_dim: Features per asset (148).
            global_dim: Global + opponent features (29 = 25 + 4).
            d_model: Transformer model dimension (128).
            n_heads: Attention heads (4, giving 32-dim per head).
            n_layers: Transformer encoder layers (3).
            dim_ff: Feed-forward hidden dimension (512).
            lstm_hidden: LSTM hidden state dimension (128).
            action_dim: Output dimension for portfolio weights (6).
            dropout: Dropout rate (0.1).
            normalize_observations: Scale raw observations before the network.
            observe_portfolio: Whether the policy sees its own portfolio value
                and cash share.
        """
        super().__init__()
        self.normalize_observations = normalize_observations
        self.observe_portfolio = observe_portfolio
        self.num_assets = num_assets
        self.per_asset_dim = per_asset_dim
        self.global_dim = global_dim
        self.d_model = d_model
        self.lstm_hidden = lstm_hidden

        # Per-asset tokenizers: Linear(148, 128) -> LayerNorm -> GELU
        # Source: PLAN Part 5, line 390
        self.asset_tokenizers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(per_asset_dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                )
                for _ in range(num_assets)
            ]
        )

        # Global CLS tokenizer: Linear(29, 128) -> LayerNorm -> GELU
        # Source: PLAN Part 5, line 391
        self.cls_tokenizer = nn.Sequential(
            nn.Linear(global_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Transformer encoder (3 pre-norm layers, no positional encoding)
        # Source: PLAN Part 5, lines 394-401
        self.transformer_layers = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, dim_ff, dropout)
                for _ in range(n_layers)
            ]
        )

        # LSTM: CLS token output -> temporal memory
        # Source: PLAN Part 5, lines 404-408
        self.lstm = nn.LSTMCell(d_model, lstm_hidden)

        # Policy head: Linear(lstm_hidden, 256) -> GELU -> Linear(256, action_dim)
        # Source: PLAN Part 5, lines 411-412
        self.policy_head = nn.Sequential(
            nn.Linear(lstm_hidden, 256),
            nn.GELU(),
            nn.Linear(256, action_dim),
        )

        # Initialize policy head bias so initial Dirichlet alpha ≈ 4.0
        # (softplus(3.0) + 1.0 ≈ 4.05), giving per-component std ≈ 0.074
        nn.init.constant_(self.policy_head[-1].bias, 3.0)

        # Value head: Linear(128, 256) -> GELU -> Linear(256, 1)
        # Source: PLAN Part 5, lines 413-414
        self.value_head = nn.Sequential(
            nn.Linear(lstm_hidden, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    @classmethod
    def from_config(
        cls, config: StudentConfig, num_assets: int = 5
    ) -> AssetTemporalTransformer:
        """Build the network described by a student config.

        Args:
            config: Student configuration.
            num_assets: Number of tradeable assets.

        Returns:
            Untrained network.
        """
        return cls(
            num_assets=num_assets,
            d_model=config.hidden_dim,
            n_layers=config.num_layers,
            n_heads=config.num_heads,
            dim_ff=config.dim_ff or config.hidden_dim * 4,
            lstm_hidden=config.lstm_hidden,
            dropout=config.dropout,
            normalize_observations=config.normalize_observations,
            observe_portfolio=config.observe_portfolio,
        )

    def forward(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """Forward pass through the full network.

        Args:
            obs: Observation tensor shape (batch, 769).
            lstm_state: Tuple of (h, c) each shape (batch, lstm_hidden).
                If None, initializes to zeros.

        Returns:
            Tuple of (policy_logits, value, new_lstm_state):
                policy_logits: shape (batch, action_dim) — raw logits before softmax
                value: shape (batch, 1)
                new_lstm_state: tuple of (h, c)
        """
        cls_output = self._encode(obs)

        # LSTM temporal memory
        if lstm_state is None:
            h, c = self.init_lstm_state(obs.shape[0], obs.device)
        else:
            h, c = lstm_state

        h_new, c_new = self.lstm(cls_output, (h, c))

        # Output heads
        policy_logits = self.policy_head(h_new)
        value = self.value_head(h_new)

        return policy_logits, value, (h_new, c_new)

    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations up to the LSTM input.

        This part has no memory, so steps of a sequence can form the batch.

        Args:
            obs: Observation tensor shape (batch, 769).

        Returns:
            CLS token output, shape (batch, d_model).
        """
        if self.normalize_observations:
            obs = normalize_observation(obs, self.num_assets)
        if not self.observe_portfolio:
            keep = torch.ones(obs.shape[-1], device=obs.device, dtype=obs.dtype)
            start = self.num_assets * self.per_asset_dim
            keep[[start + i for i in PORTFOLIO_FEATURES]] = 0.0
            obs = obs * keep

        # Split observation into per-asset blocks + global block
        # Per-asset: obs[:, i*148:(i+1)*148] for i in 0..4
        # Global: obs[:, 5*148:] = obs[:, 740:] -> 29 dims (25 global + 4 opponent)
        tokens = []
        for i in range(self.num_assets):
            start = i * self.per_asset_dim
            end = start + self.per_asset_dim
            asset_features = obs[:, start:end]
            token = self.asset_tokenizers[i](asset_features)
            tokens.append(token)

        # CLS token from global + opponent features
        global_features = obs[:, self.num_assets * self.per_asset_dim :]
        cls_token = self.cls_tokenizer(global_features)
        tokens.append(cls_token)

        # Stack tokens: (batch, 6, d_model)
        x = torch.stack(tokens, dim=1)

        # Transformer encoder (no positional encoding — permutation equivariant)
        for layer in self.transformer_layers:
            x = layer(x)

        # CLS token output (last token)
        return x[:, -1, :]

    def mean_action_sequence(self, obs: torch.Tensor) -> torch.Tensor:
        """Mean action at every step of whole episodes, starting without memory.

        Args:
            obs: Observations, shape (episodes, steps, 769).

        Returns:
            Weights of shape (episodes, steps, action_dim).
        """
        episodes, steps = obs.shape[:2]
        encoded = self._encode(obs.flatten(0, 1)).unflatten(0, (episodes, steps))
        state = self.init_lstm_state(episodes, obs.device)
        hidden = []
        for t in range(steps):
            state = self.lstm(encoded[:, t], state)
            hidden.append(state[0])
        logits = self.policy_head(torch.stack(hidden, dim=1))
        concentration = F.softplus(logits) + 1.0
        return concentration / concentration.sum(dim=-1, keepdim=True)

    def evaluate_sequence(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate stored actions of consecutive steps.

        Equivalent to calling get_action_and_value step by step, but the
        transformer processes all steps at once.

        Args:
            obs: Observations, shape (steps, 769).
            actions: Actions taken, shape (steps, action_dim).
            lstm_state: LSTM state before the first step, each (1, lstm_hidden).

        Returns:
            Tuple of (log_prob, entropy, value), each of shape (steps,).
        """
        encoded = self._encode(obs)
        hidden = []
        for t in range(obs.shape[0]):
            lstm_state = self.lstm(encoded[t : t + 1], lstm_state)
            hidden.append(lstm_state[0])
        h = torch.cat(hidden)
        concentration = F.softplus(self.policy_head(h)) + 1.0
        dirichlet = torch.distributions.Dirichlet(concentration)
        actions = actions.clamp(1e-6, 1.0 - 1e-6)
        actions = actions / actions.sum(dim=-1, keepdim=True)
        return (
            dirichlet.log_prob(actions),
            dirichlet.entropy(),
            self.value_head(h).squeeze(-1),
        )

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """PPO-compatible interface: get action, log_prob, entropy, value.

        Uses softmax policy for portfolio weight distribution.

        Args:
            obs: Observation tensor shape (batch, 769).
            lstm_state: LSTM state or None.
            action: If provided, compute log_prob for this action.

        Returns:
            Tuple of (action, log_prob, entropy, value, new_lstm_state).
        """
        policy_logits, value, new_lstm_state = self.forward(obs, lstm_state)

        # Dirichlet distribution for portfolio weights (lives on the simplex)
        # softplus ensures positivity; +1.0 guarantees alpha >= 1 (no corner
        # singularities). softplus is linear for large logits — no exp blow-up
        # over 1M+ steps. Initial alpha ≈ 4.0 (via bias init) gives moderate
        # exploration (std ≈ 0.074 per component).
        # Source: PLAN Section 4.7; Xue & Ye (2025) use identical parameterization
        concentration = F.softplus(policy_logits) + 1.0
        dirichlet = torch.distributions.Dirichlet(concentration)

        if action is None:
            action = dirichlet.sample()

        # Clamp and renormalize to stay on the simplex for log_prob.
        # Use safe_action as the returned action so buffer and log_prob
        # are computed on the same value — no mismatch during PPO updates.
        action = action.clamp(1e-6, 1.0 - 1e-6)
        action = action / action.sum(dim=-1, keepdim=True)
        log_prob = dirichlet.log_prob(action)

        # Entropy of the Dirichlet distribution
        entropy = dirichlet.entropy()

        return action, log_prob, entropy, value, new_lstm_state

    def get_mean_action(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Return the mean of the Dirichlet policy, for evaluation.

        Args:
            obs: Observation tensor shape (batch, 769).
            lstm_state: LSTM state or None.

        Returns:
            Tuple of (weights, new_lstm_state).
        """
        policy_logits, _, new_lstm_state = self.forward(obs, lstm_state)
        concentration = F.softplus(policy_logits) + 1.0
        return concentration / concentration.sum(-1, keepdim=True), new_lstm_state

    def get_value(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Get value estimate only (for bootstrapping).

        Args:
            obs: Observation tensor.
            lstm_state: LSTM state or None.

        Returns:
            Value tensor shape (batch, 1).
        """
        _, value, _ = self.forward(obs, lstm_state)
        return value

    def init_lstm_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize LSTM state to zeros.

        Called at episode start per PLAN Part 5, line 407.

        Args:
            batch_size: Batch dimension.
            device: Torch device.

        Returns:
            Tuple of (h, c) each shape (batch_size, lstm_hidden).
        """
        dev = device or next(self.parameters()).device
        h = torch.zeros(batch_size, self.lstm_hidden, device=dev)
        c = torch.zeros(batch_size, self.lstm_hidden, device=dev)
        return h, c
