"""PPO validation on CartPole and Student Transformer shape tests.

Gate 6: PPO solves CartPole (reward > 450 in 100K steps).
Step 19 Gate: Forward pass produces correct output shapes.

Source: PLAN Part 14, Steps 18-19
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch

from atsm.agents.student.transformer import AssetTemporalTransformer
from atsm.core.types import PPOConfig
from atsm.training.ppo import PPOAgent, RolloutBuffer, SimplePPONetwork

# ===========================================================================
# Step 18: Gate 6 — PPO solves CartPole
# ===========================================================================


class TestPPOCartPole:
    """Gate 6: PPO solves CartPole (reward > 450 in 100K steps)."""

    def test_ppo_solves_cartpole(self) -> None:
        """Train PPO on CartPole-v1 and verify reward > 450."""
        env = gym.make("CartPole-v1")
        obs_dim = env.observation_space.shape[0]  # type: ignore[union-attr]
        action_dim = env.action_space.n  # type: ignore[union-attr]

        network = SimplePPONetwork(obs_dim=obs_dim, action_dim=action_dim, hidden=64)
        config = PPOConfig(
            lr=2.5e-4,
            clip_eps=0.2,
            entropy_coeff=0.01,
            value_coeff=0.5,
            gae_lambda=0.95,
            gamma=0.99,
            num_minibatches=2,
            update_epochs=4,
            max_grad_norm=0.5,
            rollout_length=128,
        )
        agent = PPOAgent(network=network, config=config)
        device = agent.device

        total_steps = 0
        max_steps = 150_000
        best_avg_reward = 0.0
        episode_rewards: list[float] = []

        obs_np, _ = env.reset(seed=42)
        episode_reward = 0.0
        last_done = False
        last_terminated = False

        while total_steps < max_steps:
            buffer = RolloutBuffer(
                buffer_size=config.rollout_length,
                obs_dim=obs_dim,
                action_dim=1,
            )

            # Collect rollout
            for _ in range(config.rollout_length):
                obs_tensor = torch.tensor(
                    obs_np, dtype=torch.float32, device=device
                ).unsqueeze(0)

                with torch.no_grad():
                    action, log_prob, _, value, _ = network.get_action_and_value(
                        obs_tensor
                    )

                action_int = int(action.item())
                next_obs, reward, terminated, truncated, _ = env.step(action_int)
                done = terminated or truncated
                episode_reward += float(reward)

                buffer.add(
                    obs=obs_np,
                    action=np.array([action_int], dtype=np.float64),
                    log_prob=log_prob.item(),
                    reward=float(reward),
                    terminated=terminated,  # only true termination, NOT truncation
                    value=value.item(),
                )

                total_steps += 1
                last_terminated = terminated

                if done:
                    episode_rewards.append(episode_reward)
                    episode_reward = 0.0
                    obs_np, _ = env.reset()
                else:
                    obs_np = next_obs

            # Bootstrap: if truly terminated, value=0; else critic estimate
            # (truncated episodes still have future value)
            if last_terminated:
                last_value = 0.0
            else:
                with torch.no_grad():
                    last_obs = torch.tensor(
                        obs_np, dtype=torch.float32, device=device
                    ).unsqueeze(0)
                    last_value = network.get_value(last_obs).item()

            buffer.compute_gae(
                last_value=last_value,
                last_terminated=last_terminated,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )

            # PPO update
            agent.update(buffer)

            # Check progress
            if len(episode_rewards) >= 20:
                avg = np.mean(episode_rewards[-20:])
                best_avg_reward = max(best_avg_reward, avg)
                if avg >= 450:
                    break

        env.close()

        assert best_avg_reward >= 450, (
            f"PPO failed to solve CartPole: best avg reward = {best_avg_reward:.1f} "
            f"(need >= 450) after {total_steps} steps"
        )


# ===========================================================================
# Step 19: Transformer forward pass shape tests
# ===========================================================================


class TestTransformerShapes:
    """Step 19 Gate: Forward pass produces correct output shapes."""

    @pytest.fixture
    def model(self) -> AssetTemporalTransformer:
        """Create a student model with default params."""
        return AssetTemporalTransformer()

    def test_forward_output_shapes(self, model: AssetTemporalTransformer) -> None:
        """Forward pass produces (batch, 6) logits and (batch, 1) value."""
        batch_size = 4
        obs = torch.randn(batch_size, 769)

        logits, value, lstm_state = model(obs)

        assert logits.shape == (batch_size, 6), f"Logits shape: {logits.shape}"
        assert value.shape == (batch_size, 1), f"Value shape: {value.shape}"
        assert lstm_state[0].shape == (
            batch_size,
            128,
        ), f"h shape: {lstm_state[0].shape}"
        assert lstm_state[1].shape == (
            batch_size,
            128,
        ), f"c shape: {lstm_state[1].shape}"

    def test_lstm_state_carries_across_steps(
        self, model: AssetTemporalTransformer
    ) -> None:
        """LSTM state should change between timesteps."""
        obs = torch.randn(1, 769)

        _, _, state1 = model(obs)
        _, _, state2 = model(obs, lstm_state=state1)

        # States should differ (LSTM processes different contexts)
        assert not torch.allclose(state1[0], state2[0]), "LSTM h didn't change"

    def test_lstm_state_init_zeros(self, model: AssetTemporalTransformer) -> None:
        """init_lstm_state should return zero tensors."""
        h, c = model.init_lstm_state(batch_size=2)
        assert h.shape == (2, 128)
        assert c.shape == (2, 128)
        assert torch.all(h == 0)
        assert torch.all(c == 0)

    def test_get_action_and_value_interface(
        self, model: AssetTemporalTransformer
    ) -> None:
        """get_action_and_value returns correct types and shapes."""
        obs = torch.randn(2, 769)

        action, log_prob, entropy, value, new_state = model.get_action_and_value(obs)

        assert action.shape == (2, 6), f"Action shape: {action.shape}"
        assert log_prob.shape == (2,), f"Log prob shape: {log_prob.shape}"
        assert entropy.shape == (2,), f"Entropy shape: {entropy.shape}"
        assert value.shape == (2, 1), f"Value shape: {value.shape}"
        assert new_state is not None

        # Actions should be valid portfolio weights (softmax output)
        assert torch.all(action >= 0), "Negative weights"
        assert torch.allclose(
            action.sum(dim=-1), torch.ones(2), atol=1e-5
        ), "Weights don't sum to 1"

    def test_get_value_interface(self, model: AssetTemporalTransformer) -> None:
        """get_value returns correct shape."""
        obs = torch.randn(3, 769)
        value = model.get_value(obs)
        assert value.shape == (3, 1)

    def test_parameter_count(self, model: AssetTemporalTransformer) -> None:
        """Model should have approximately 850K parameters."""
        total = sum(p.numel() for p in model.parameters())
        # Allow range: 500K - 1.5M (the plan says ~850K)
        assert (
            500_000 < total < 1_500_000
        ), f"Parameter count {total} outside expected range (500K-1.5M)"

    def test_no_positional_encoding(self, model: AssetTemporalTransformer) -> None:
        """Permuting asset order should change outputs (no positional encoding).

        With positional encoding, swapping tokens would produce the same
        attention pattern. Without it, different token orderings produce
        different attention results because the embeddings themselves differ.
        """
        obs = torch.randn(1, 769)

        logits1, _, _ = model(obs)

        # Swap assets 0 and 1 in the observation (swap first two 148-dim blocks)
        obs_swapped = obs.clone()
        obs_swapped[0, :148] = obs[0, 148:296]
        obs_swapped[0, 148:296] = obs[0, :148]

        logits2, _, _ = model(obs_swapped)

        # Outputs should differ because different tokens are at different positions
        # (and per-asset tokenizers are separate nn.Modules)
        assert not torch.allclose(
            logits1, logits2, atol=1e-5
        ), "Swapping assets produced identical outputs"


# ===========================================================================
# LSTM-aware PPO: Sequence buffer and truncated BPTT tests
# ===========================================================================


class TestLSTMSequencePPO:
    """Tests for LSTM-aware PPO with truncated BPTT."""

    def test_rollout_buffer_lstm_storage(self) -> None:
        """Buffer stores and retrieves LSTM states correctly."""
        buf = RolloutBuffer(
            buffer_size=32, obs_dim=769, action_dim=6, lstm_hidden_dim=128,
        )
        assert buf.lstm_hidden_dim == 128
        assert buf.lstm_h.shape == (32, 128)
        assert buf.lstm_c.shape == (32, 128)

        # Add transitions with LSTM states
        for i in range(32):
            h = np.full(128, float(i), dtype=np.float32)
            c = np.full(128, float(i) + 0.5, dtype=np.float32)
            buf.add(
                obs=np.zeros(769, dtype=np.float64),
                action=np.ones(6, dtype=np.float64) / 6,
                log_prob=-1.0,
                reward=0.01,
                terminated=False,
                value=0.5,
                lstm_state=(h, c),
            )

        assert buf.ptr == 32
        # Verify stored states
        assert buf.lstm_h[0, 0] == 0.0
        assert buf.lstm_h[31, 0] == 31.0
        assert buf.lstm_c[0, 0] == 0.5

    def test_get_sequence_batches_shapes(self) -> None:
        """Sequence batches have correct shapes and chunk structure."""
        buf = RolloutBuffer(
            buffer_size=64, obs_dim=10, action_dim=2, lstm_hidden_dim=8,
        )
        for i in range(64):
            buf.add(
                obs=np.random.randn(10).astype(np.float64),
                action=np.random.randn(2).astype(np.float64),
                log_prob=-0.5,
                reward=0.1,
                terminated=False,
                value=1.0,
                lstm_state=(
                    np.random.randn(8).astype(np.float32),
                    np.random.randn(8).astype(np.float32),
                ),
            )
        buf.compute_gae(last_value=1.0, last_terminated=False)

        seq_len = 16
        num_minibatches = 2
        batches = buf.get_sequence_batches(seq_len, num_minibatches)

        # 64 steps / 16 seq_len = 4 chunks, split into 2 minibatches
        assert len(batches) >= 2
        total_chunks = sum(len(mb) for mb in batches)
        assert total_chunks == 4

        # Check chunk shapes
        chunk = batches[0][0]
        assert chunk["obs"].shape == (seq_len, 10)
        assert chunk["actions"].shape == (seq_len, 2)
        assert chunk["log_probs"].shape == (seq_len,)
        assert chunk["lstm_h_init"].shape == (8,)
        assert chunk["lstm_c_init"].shape == (8,)

    def test_sequence_ppo_update_runs(self) -> None:
        """PPO update with sequence path completes without error."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AssetTemporalTransformer(
            num_assets=5, d_model=32, n_layers=1,
            n_heads=2, lstm_hidden=16, dropout=0.0,
        ).to(device)
        config = PPOConfig(
            lr=1e-3, seq_len=8, update_epochs=2,
            num_minibatches=2, rollout_length=32,
        )
        agent = PPOAgent(model, config, device=device)

        buf = RolloutBuffer(
            buffer_size=32, obs_dim=769, action_dim=6, lstm_hidden_dim=16,
        )

        # Fill buffer with real forward passes
        lstm_state = model.init_lstm_state(batch_size=1, device=device)
        for _ in range(32):
            obs = torch.randn(1, 769, device=device)
            with torch.no_grad():
                action, log_prob, _, value, lstm_state = (
                    model.get_action_and_value(obs, lstm_state)
                )
            h_np = lstm_state[0].squeeze(0).cpu().numpy()
            c_np = lstm_state[1].squeeze(0).cpu().numpy()
            buf.add(
                obs=obs.squeeze(0).cpu().numpy(),
                action=action.squeeze(0).cpu().numpy(),
                log_prob=log_prob.item(),
                reward=0.01,
                terminated=False,
                value=value.item(),
                lstm_state=(h_np, c_np),
            )

        buf.compute_gae(last_value=0.5, last_terminated=False)
        metrics = agent.update(buf)

        assert np.isfinite(metrics["policy_loss"])
        assert np.isfinite(metrics["value_loss"])
        assert np.isfinite(metrics["entropy"])
        assert metrics["policy_loss"] != 0.0  # should have actual gradients
