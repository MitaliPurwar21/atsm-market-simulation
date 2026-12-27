"""Custom PPO implementation (CleanRL-style) with GAE and LSTM support.

Features:
- Rollout buffer storing (obs, action, log_prob, reward, done, value)
- GAE advantage computation with bootstrapping on truncation
- Clipped surrogate objective with entropy bonus
- Gradient clipping
- LSTM state reset on episode boundaries
- Works with any nn.Module that has policy and value heads

Source: PLAN Part 8, lines 686-701; Part 16, lines 1241-1244
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from atsm.core.constants import ADAM_EPSILON
from atsm.core.types import PPOConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol for PPO-compatible networks
# ---------------------------------------------------------------------------


class PPONetwork(Protocol):
    """Protocol that any PPO-compatible network must satisfy."""

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,  # action
        torch.Tensor,  # log_prob
        torch.Tensor,  # entropy
        torch.Tensor,  # value
        tuple[torch.Tensor, torch.Tensor] | None,  # new lstm_state
    ]: ...

    def get_value(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor: ...

    def parameters(self) -> Any: ...

    def train(self, mode: bool = True) -> Any: ...


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------


class RolloutBuffer:
    """Stores rollout data for PPO updates.

    Stores (obs, action, log_prob, reward, done, value) tuples collected
    during environment interaction. Supports GAE advantage computation
    with proper bootstrapping on truncation.

    Source: PLAN Part 8, line 687
    """

    def __init__(self, buffer_size: int, obs_dim: int, action_dim: int, lstm_hidden_dim: int = 0) -> None:
        """Initialize the rollout buffer.

        Args:
            buffer_size: Maximum number of transitions to store.
            obs_dim: Observation dimension.
            action_dim: Action dimension.
            lstm_hidden_dim: LSTM hidden state dimension (0 = no LSTM).
        """
        self.buffer_size = buffer_size
        self.obs = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.terminateds = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.advantages = np.zeros(buffer_size, dtype=np.float32)
        self.returns = np.zeros(buffer_size, dtype=np.float32)
        self.lstm_hidden_dim = lstm_hidden_dim
        if lstm_hidden_dim > 0:
            self.lstm_h = np.zeros((buffer_size, lstm_hidden_dim), dtype=np.float32)
            self.lstm_c = np.zeros((buffer_size, lstm_hidden_dim), dtype=np.float32)
        self.ptr = 0

    def add(
        self,
        obs: NDArray[np.float64],
        action: NDArray[np.float64],
        log_prob: float,
        reward: float,
        terminated: bool,
        value: float,
        lstm_state: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    ) -> None:
        """Add a transition to the buffer.

        Args:
            obs: Observation.
            action: Action taken.
            log_prob: Log probability of the action.
            reward: Reward received.
            terminated: Whether episode truly ended (NOT truncated).
                Truncated episodes still have future value; terminated
                episodes have V(s_terminal) = 0.
            value: Value estimate V(s).
            lstm_state: Optional tuple of (h, c) numpy arrays for LSTM state.
        """
        idx = self.ptr
        self.obs[idx] = obs.astype(np.float32)
        self.actions[idx] = action.astype(np.float32)
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.terminateds[idx] = float(terminated)
        self.values[idx] = value
        if lstm_state is not None and self.lstm_hidden_dim > 0:
            self.lstm_h[idx] = lstm_state[0]
            self.lstm_c[idx] = lstm_state[1]
        self.ptr += 1

    def compute_gae(
        self,
        last_value: float,
        last_terminated: bool,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute Generalized Advantage Estimation (GAE).

        Only TRUE terminations (not truncations) zero out the bootstrap.
        Truncated episodes still have future value — the episode was
        cut short by a time limit, not by the agent failing.

        Reference: Schulman et al. (2015), "High-Dimensional Continuous
        Control Using Generalized Advantage Estimation"

        Source: PLAN Part 8, lines 688-693

        Args:
            last_value: V(s) for the state after the last stored step.
                Critic estimate if ongoing/truncated, 0.0 if terminated.
            last_terminated: Whether the last step truly terminated
                (not truncated).
            gamma: Discount factor.
            gae_lambda: GAE lambda for bias-variance tradeoff.
        """
        n = self.ptr
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 1.0 - float(last_terminated)
                next_value = last_value
            else:
                # terminateds[t] = True only for genuine episode endings.
                # Truncations do NOT zero the bootstrap.
                next_non_terminal = 1.0 - self.terminateds[t]
                next_value = self.values[t + 1]

            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns[: self.ptr] = self.advantages[: self.ptr] + self.values[: self.ptr]

    def get_batches(self, num_minibatches: int) -> list[dict[str, torch.Tensor]]:
        """Split buffer into shuffled minibatches for PPO update.

        Args:
            num_minibatches: Number of minibatches to create.

        Returns:
            List of dicts, each containing tensors for one minibatch.
        """
        n = self.ptr
        indices = np.arange(n)
        np.random.shuffle(indices)
        batch_size = n // num_minibatches

        batches = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]
            batches.append(
                {
                    "obs": torch.tensor(self.obs[idx], dtype=torch.float32),
                    "actions": torch.tensor(self.actions[idx], dtype=torch.float32),
                    "log_probs": torch.tensor(self.log_probs[idx], dtype=torch.float32),
                    "advantages": torch.tensor(
                        self.advantages[idx], dtype=torch.float32
                    ),
                    "returns": torch.tensor(self.returns[idx], dtype=torch.float32),
                    "values": torch.tensor(self.values[idx], dtype=torch.float32),
                }
            )

        return batches

    def get_sequence_batches(self, seq_len: int, num_minibatches: int) -> list[list[dict[str, torch.Tensor]]]:
        """Split buffer into sequence chunks for LSTM-aware PPO.

        Returns list of minibatches. Each minibatch is a list of chunk dicts.
        Each chunk dict has:
            obs: (seq_len, obs_dim)
            actions: (seq_len, action_dim)
            log_probs: (seq_len,)
            advantages: (seq_len,)
            returns: (seq_len,)
            values: (seq_len,)
            lstm_h_init: (lstm_hidden_dim,) -- h at start of chunk
            lstm_c_init: (lstm_hidden_dim,) -- c at start of chunk

        Args:
            seq_len: Sequence chunk length for truncated BPTT.
            num_minibatches: Number of minibatches to create.

        Returns:
            List of minibatches, each a list of chunk dicts.
        """
        n = self.ptr
        num_chunks = n // seq_len  # truncate remainder

        # Build all chunks
        chunks = []
        for i in range(num_chunks):
            start = i * seq_len
            end = start + seq_len
            sl = slice(start, end)
            chunks.append({
                "obs": torch.tensor(self.obs[sl], dtype=torch.float32),
                "actions": torch.tensor(self.actions[sl], dtype=torch.float32),
                "log_probs": torch.tensor(self.log_probs[sl], dtype=torch.float32),
                "advantages": torch.tensor(self.advantages[sl], dtype=torch.float32),
                "returns": torch.tensor(self.returns[sl], dtype=torch.float32),
                "values": torch.tensor(self.values[sl], dtype=torch.float32),
                "lstm_h_init": torch.tensor(self.lstm_h[start], dtype=torch.float32),
                "lstm_c_init": torch.tensor(self.lstm_c[start], dtype=torch.float32),
            })

        # Shuffle chunks (not steps within chunks!)
        np.random.shuffle(chunks)

        # Group into minibatches
        chunks_per_batch = max(len(chunks) // num_minibatches, 1)
        batches: list[list[dict[str, torch.Tensor]]] = []
        for start in range(0, len(chunks), chunks_per_batch):
            batches.append(chunks[start:start + chunks_per_batch])

        return batches

    def reset(self) -> None:
        """Reset the buffer pointer for new rollout collection."""
        self.ptr = 0
        if self.lstm_hidden_dim > 0:
            self.lstm_h[:] = 0
            self.lstm_c[:] = 0


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------


class PPOAgent:
    """Proximal Policy Optimization agent.

    Manages the training loop: collects rollouts, computes GAE, and
    performs clipped surrogate updates on the policy and value networks.

    Source: PLAN Part 8, lines 686-701; Part 16, lines 1241-1244
    """

    def __init__(
        self,
        network: Any,
        config: PPOConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Initialize the PPO agent.

        Args:
            network: Neural network with get_action_and_value() and
                get_value() methods. Must be a torch.nn.Module subclass.
            config: PPO hyperparameters. Uses defaults if None.
            device: Torch device (cpu or cuda).
        """
        self.config = config or PPOConfig()
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.network = network.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.config.lr,
            eps=ADAM_EPSILON,
        )

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        """Perform PPO update from a filled rollout buffer.

        Runs multiple epochs of minibatch updates with clipped surrogate
        objective, value loss, and entropy bonus.

        Source: PLAN Part 8, lines 694-696

        Args:
            buffer: Filled rollout buffer with computed advantages.

        Returns:
            Dict of training metrics (policy_loss, value_loss, entropy,
            approx_kl, clip_fraction).
        """
        cfg = self.config

        # Advantages are normalized per-minibatch below (not per-rollout)
        # This matches SB3/CleanRL behavior for better training stability.

        # Metrics accumulated as 0-d GPU tensors — one sync at end of update
        # instead of ~4 syncs per minibatch. Cuts per-update CUDA stalls from
        # ~256 to ~1 (or ~epochs*minibatches when target_kl early-stop active).
        device = self.device
        acc_policy_loss = torch.zeros((), device=device)
        acc_value_loss = torch.zeros((), device=device)
        acc_entropy = torch.zeros((), device=device)
        acc_approx_kl = torch.zeros((), device=device)
        acc_clip_frac = torch.zeros((), device=device)
        num_updates = 0

        self.network.train()
        kl_exceeded = False

        # Choose sequence-aware or standard path
        use_sequences = (
            cfg.seq_len > 0
            and hasattr(buffer, 'lstm_hidden_dim')
            and buffer.lstm_hidden_dim > 0
        )

        if use_sequences:
            for _epoch in range(cfg.update_epochs):
                if kl_exceeded:
                    break
                seq_batches = buffer.get_sequence_batches(cfg.seq_len, cfg.num_minibatches)

                for minibatch_chunks in seq_batches:
                    # Process each chunk sequentially, accumulate loss
                    all_new_log_probs: list[torch.Tensor] = []
                    all_entropies: list[torch.Tensor] = []
                    all_new_values: list[torch.Tensor] = []
                    all_old_log_probs: list[torch.Tensor] = []
                    all_advantages: list[torch.Tensor] = []
                    all_returns: list[torch.Tensor] = []
                    all_old_values: list[torch.Tensor] = []

                    for chunk in minibatch_chunks:
                        c_obs = chunk["obs"].to(self.device)          # (seq_len, obs_dim)
                        c_actions = chunk["actions"].to(self.device)   # (seq_len, action_dim)
                        c_h = chunk["lstm_h_init"].to(self.device).unsqueeze(0)  # (1, hidden)
                        c_c = chunk["lstm_c_init"].to(self.device).unsqueeze(0)  # (1, hidden)

                        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = (c_h, c_c)

                        if hasattr(self.network, "evaluate_sequence"):
                            seq_lp, seq_ent, seq_val = self.network.evaluate_sequence(
                                c_obs, c_actions, (c_h, c_c)
                            )
                            all_new_log_probs.append(seq_lp.unsqueeze(-1))
                            all_entropies.append(seq_ent.unsqueeze(-1))
                            all_new_values.append(seq_val.unsqueeze(-1))
                            all_old_log_probs.append(chunk["log_probs"].to(self.device))
                            all_advantages.append(chunk["advantages"].to(self.device))
                            all_returns.append(chunk["returns"].to(self.device))
                            all_old_values.append(chunk["values"].to(self.device))
                            continue

                        # Forward through chunk sequentially
                        chunk_log_probs: list[torch.Tensor] = []
                        chunk_entropies: list[torch.Tensor] = []
                        chunk_values: list[torch.Tensor] = []

                        for t in range(cfg.seq_len):
                            obs_t = c_obs[t].unsqueeze(0)        # (1, obs_dim)
                            act_t = c_actions[t].unsqueeze(0)    # (1, action_dim)

                            _, lp, ent, val, lstm_state = self.network.get_action_and_value(
                                obs_t, lstm_state=lstm_state, action=act_t
                            )
                            chunk_log_probs.append(lp)
                            chunk_entropies.append(ent)
                            chunk_values.append(val.squeeze(-1))

                        all_new_log_probs.append(torch.stack(chunk_log_probs))
                        all_entropies.append(torch.stack(chunk_entropies))
                        all_new_values.append(torch.stack(chunk_values))
                        all_old_log_probs.append(chunk["log_probs"].to(self.device))
                        all_advantages.append(chunk["advantages"].to(self.device))
                        all_returns.append(chunk["returns"].to(self.device))
                        all_old_values.append(chunk["values"].to(self.device))

                    # Concatenate across all chunks in this minibatch
                    new_log_prob = torch.cat([x.squeeze(-1) for x in all_new_log_probs])
                    entropy = torch.cat([x.squeeze(-1) for x in all_entropies])
                    new_value = torch.cat([x.squeeze(-1) for x in all_new_values])
                    b_log_probs = torch.cat(all_old_log_probs)
                    b_advantages = torch.cat(all_advantages)
                    b_returns = torch.cat(all_returns)

                    # Normalize advantages
                    b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

                    # Standard PPO loss (identical to non-sequence path)
                    log_ratio = new_log_prob - b_log_probs
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        approx_kl_t = ((ratio - 1) - log_ratio).mean()
                        clip_frac_t = (torch.abs(ratio - 1.0) > cfg.clip_eps).float().mean()

                    # Sync KL scalar only when target_kl is active (early-stop
                    # check needs CPU int). Otherwise, approx_kl stays on GPU
                    # and is accumulated sync-free.
                    if cfg.target_kl is not None:
                        if approx_kl_t.item() > cfg.target_kl:
                            kl_exceeded = True
                            break

                    surr1 = ratio * b_advantages
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_advantages
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = 0.5 * ((new_value - b_returns) ** 2).mean()
                    entropy_loss = entropy.mean()

                    loss = policy_loss + cfg.value_coeff * value_loss - cfg.entropy_coeff * entropy_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.network.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()

                    acc_policy_loss += policy_loss.detach()
                    acc_value_loss += value_loss.detach()
                    acc_entropy += entropy_loss.detach()
                    acc_approx_kl += approx_kl_t
                    acc_clip_frac += clip_frac_t
                    num_updates += 1
        else:
            # --- Standard shuffled minibatch path (non-LSTM) ---
            for _epoch in range(cfg.update_epochs):
                if kl_exceeded:
                    break
                batches = buffer.get_batches(cfg.num_minibatches)

                for batch in batches:
                    b_obs = batch["obs"].to(self.device)
                    b_actions = batch["actions"].to(self.device)
                    b_log_probs = batch["log_probs"].to(self.device)
                    b_advantages = batch["advantages"].to(self.device)
                    b_returns = batch["returns"].to(self.device)
                    b_values = batch["values"].to(self.device)

                    # Normalize advantages per-minibatch (SB3/CleanRL pattern)
                    b_advantages = (b_advantages - b_advantages.mean()) / (
                        b_advantages.std() + 1e-8
                    )

                    # Get current policy's log_prob of the stored actions
                    _, new_log_prob, entropy, new_value, _ = (
                        self.network.get_action_and_value(b_obs, action=b_actions)
                    )

                    # PPO clipped surrogate objective
                    log_ratio = new_log_prob - b_log_probs
                    ratio = torch.exp(log_ratio)

                    # Approximate KL divergence for monitoring + early stopping
                    with torch.no_grad():
                        approx_kl_t = ((ratio - 1) - log_ratio).mean()
                        clip_frac_t = (
                            (torch.abs(ratio - 1.0) > cfg.clip_eps).float().mean()
                        )

                    # KL early stopping — sync only when target_kl set
                    if cfg.target_kl is not None:
                        if approx_kl_t.item() > cfg.target_kl:
                            kl_exceeded = True
                            break

                    # Clipped surrogate loss
                    surr1 = ratio * b_advantages
                    surr2 = (
                        torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                        * b_advantages
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Value loss (simple MSE — value clipping with policy clip_eps
                    # is too tight for environments with large value ranges)
                    new_value = new_value.squeeze(-1)
                    value_loss = 0.5 * ((new_value - b_returns) ** 2).mean()

                    # Entropy bonus (encourages exploration)
                    entropy_loss = entropy.mean()

                    # Total loss
                    loss = (
                        policy_loss
                        + cfg.value_coeff * value_loss
                        - cfg.entropy_coeff * entropy_loss
                    )

                    # Gradient update
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.network.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()

                    acc_policy_loss += policy_loss.detach()
                    acc_value_loss += value_loss.detach()
                    acc_entropy += entropy_loss.detach()
                    acc_approx_kl += approx_kl_t
                    acc_clip_frac += clip_frac_t
                    num_updates += 1

        num_updates = max(num_updates, 1)
        # Single GPU→CPU sync for all 5 metrics at end of update
        inv = 1.0 / num_updates
        metrics_gpu = torch.stack([
            acc_policy_loss * inv,
            acc_value_loss * inv,
            acc_entropy * inv,
            acc_approx_kl * inv,
            acc_clip_frac * inv,
        ])
        pl, vl, ent, kl, cf = metrics_gpu.cpu().tolist()
        return {
            "policy_loss": pl,
            "value_loss": vl,
            "entropy": ent,
            "approx_kl": kl,
            "clip_fraction": cf,
        }

    def update_from_gpu(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
    ) -> dict[str, float]:
        """PPO update from pre-computed GPU tensors (no numpy round-trip).

        Identical PPO logic to update() but skips the numpy→torch→.to(device)
        path. Used by VectorizedZooSimulator where all rollout data is already
        on GPU.

        Args:
            obs: (N, obs_dim) on device.
            actions: (N, action_dim) on device.
            log_probs: (N,) old log probabilities on device.
            advantages: (N,) GAE advantages on device.
            returns: (N,) discounted returns on device.

        Returns:
            Dict of training metrics.
        """
        cfg = self.config
        n = obs.shape[0]

        # GPU-resident metric accumulators (see update() for rationale)
        device = obs.device
        acc_policy_loss = torch.zeros((), device=device)
        acc_value_loss = torch.zeros((), device=device)
        acc_entropy = torch.zeros((), device=device)
        acc_approx_kl = torch.zeros((), device=device)
        acc_clip_frac = torch.zeros((), device=device)
        num_updates = 0
        kl_exceeded = False

        self.network.train()

        for _epoch in range(cfg.update_epochs):
            if kl_exceeded:
                break
            indices = torch.randperm(n, device=obs.device)
            mb_size = n // cfg.num_minibatches

            for start in range(0, n, mb_size):
                end = min(start + mb_size, n)
                idx = indices[start:end]

                b_obs = obs[idx]
                b_actions = actions[idx]
                b_log_probs = log_probs[idx]
                b_adv = advantages[idx]
                b_ret = returns[idx]

                b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

                # bf16 mixed precision for the forward + loss. bf16 has the
                # same dynamic range as fp32 (only less mantissa precision),
                # so no GradScaler is needed — this is the standard PyTorch
                # mixed-precision pattern. On L40S this ~halves activation
                # memory in the transformer FFN (the exact layer that OOM'd
                # in job 5973800) and gives ~2x matmul throughput, which
                # also raises GPU utilisation by shrinking the idle time
                # between minibatches when ``num_minibatches`` is high.
                # Backward runs outside the autocast context: autograd
                # propagates through the cached bf16 graph and writes leaf
                # gradients in the parameter dtype (fp32).
                with torch.amp.autocast(
                    device_type=obs.device.type, dtype=torch.bfloat16,
                ):
                    _, new_log_prob, entropy, new_value, _ = (
                        self.network.get_action_and_value(b_obs, action=b_actions)
                    )

                    log_ratio = new_log_prob - b_log_probs
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        # Upcast to fp32 for the KL diagnostic. ``approx_kl =
                        # (ratio - 1) - log_ratio`` is a catastrophic-
                        # cancellation formula: at target_kl magnitudes
                        # (~0.01-0.02) bf16's ~3-decimal mantissa is below
                        # the signal level and the early-stop trigger
                        # becomes unreliable. The upcast is free — we're
                        # in no_grad and these are scalar reductions.
                        log_ratio_f32 = log_ratio.float()
                        ratio_f32 = ratio.float()
                        approx_kl_t = ((ratio_f32 - 1) - log_ratio_f32).mean()
                        clip_frac_t = (
                            (torch.abs(ratio_f32 - 1.0) > cfg.clip_eps).float().mean()
                        )

                    # KL early-stop — sync only when target_kl set
                    if cfg.target_kl is not None:
                        if approx_kl_t.item() > cfg.target_kl:
                            kl_exceeded = True
                            break

                    surr1 = ratio * b_adv
                    surr2 = (
                        torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                        * b_adv
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()

                    new_value = new_value.squeeze(-1)
                    value_loss = 0.5 * ((new_value - b_ret) ** 2).mean()
                    entropy_loss = entropy.mean()

                    loss = (
                        policy_loss
                        + cfg.value_coeff * value_loss
                        - cfg.entropy_coeff * entropy_loss
                    )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(), cfg.max_grad_norm,
                )
                self.optimizer.step()

                acc_policy_loss += policy_loss.detach()
                acc_value_loss += value_loss.detach()
                acc_entropy += entropy_loss.detach()
                acc_approx_kl += approx_kl_t
                acc_clip_frac += clip_frac_t
                num_updates += 1

        num_updates = max(num_updates, 1)
        inv = 1.0 / num_updates
        metrics_gpu = torch.stack([
            acc_policy_loss * inv,
            acc_value_loss * inv,
            acc_entropy * inv,
            acc_approx_kl * inv,
            acc_clip_frac * inv,
        ])
        pl, vl, ent, kl, cf = metrics_gpu.cpu().tolist()
        return {
            "policy_loss": pl,
            "value_loss": vl,
            "entropy": ent,
            "approx_kl": kl,
            "clip_fraction": cf,
        }


# ---------------------------------------------------------------------------
# Simple MLP Network for CartPole validation (Step 18)
# ---------------------------------------------------------------------------


class SimplePPONetwork(nn.Module):
    """Simple MLP network for PPO validation on CartPole.

    Used in Gate 6 to validate the PPO implementation solves CartPole
    before applying it to the full student architecture.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 64) -> None:
        """Initialize the simple network.

        Args:
            obs_dim: Observation dimension.
            action_dim: Number of discrete actions.
            hidden: Hidden layer size.
        """
        super().__init__()
        # Separate actor/critic networks — avoids gradient interference
        # from large value loss dominating policy learning.
        # This matches CleanRL's CartPole architecture.
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        # Orthogonal initialization (SB3/CleanRL default)
        for mod in [self.actor, self.critic]:
            for layer in mod:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.constant_(layer.bias, 0.0)
        # Small gain on actor output -> near-uniform initial probabilities
        actor_out = self.actor[-1]
        assert isinstance(actor_out, nn.Linear)
        nn.init.orthogonal_(actor_out.weight, gain=0.01)
        nn.init.constant_(actor_out.bias, 0.0)
        # Standard gain=1.0 on critic output (not sqrt(2) from the loop)
        critic_out = self.critic[-1]
        assert isinstance(critic_out, nn.Linear)
        nn.init.orthogonal_(critic_out.weight, gain=1.0)
        nn.init.constant_(critic_out.bias, 0.0)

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
        """Get action, log_prob, entropy, and value.

        Args:
            obs: Observation tensor.
            lstm_state: Ignored (no LSTM in this simple network).
            action: If provided, compute log_prob for this action instead
                of sampling a new one.

        Returns:
            Tuple of (action, log_prob, entropy, value, None).
        """
        logits = self.actor(obs)
        value = self.critic(obs)

        from torch.distributions import Categorical

        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        # For discrete actions stored as float, convert to long
        action_long = action.long().squeeze(-1)
        log_prob = dist.log_prob(action_long)
        entropy = dist.entropy()

        return action.float(), log_prob, entropy, value, None

    def get_value(
        self,
        obs: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Get value estimate only.

        Args:
            obs: Observation tensor.
            lstm_state: Ignored.

        Returns:
            Value tensor.
        """
        value: torch.Tensor = self.critic(obs)
        return value
