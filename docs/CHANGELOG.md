# Changelog

## 2026-04-10: Critical Bugfixes + GPU Optimization + Spoof Observability

### Critical Fixes

**Order ID namespace collision (KeyError: 5 crash)**
- Problem: Agent 0 (`agent_id=0`) generated order IDs starting at 0, same as the order book's seed orders (0-19). When both existed in the book, the matching engine's lookup dicts (`_order_index` and `_order_side`) got out of sync, causing a KeyError on cancel.
- Fix: Agent order IDs now start at `10_000_000 + agent_id * 100_000`. Reset per episode since the order book clears on reset, so recycled IDs are safe.
- Files: `atsm/agents/base.py`, `atsm/envs/orderbook.py`

**Wrong bootstrap observation on episode truncation**
- Problem: When an episode ended by time limit (99% of episodes), the code bootstrapped the value function using the pre-step observation (`obs_np`) instead of the post-step observation (`next_obs`). This biased all value estimates low.
- Fix: Save `next_obs` as `bootstrap_obs` before the `break` statement and use it for bootstrapping.
- File: `atsm/training/outer_loop.py`

**BC trained with softmax but PPO infers with Dirichlet**
- Problem: Behavioral cloning minimized `MSE(softmax(logits), expert_weights)` but PPO uses `softplus(logits) + 1.0` as Dirichlet concentrations. The warm start was misaligned with the inference distribution, causing val_loss to increase during BC training.
- Fix: BC now uses `concentration / concentration.sum()` (the Dirichlet mean) instead of `softmax(logits)`.
- File: `atsm/training/imitation.py`

**CPU manipulator reward off-by-one**
- Problem: `agent.act()` overwrites `_last_action` before the reward extraction code reads it. The spoof/cancel detection was reading the WRONG action (step t+1 instead of step t).
- Fix: Capture `_prev_action = agent._last_action` before calling `agent.act()`.
- File: `atsm/training/zoo_training.py`

### High Fixes

**Spoof count added to zoo observation (ZOO_OBS_DIM 156→157)**
- Problem: The manipulator agent couldn't see whether it had active spoofs. It was blind to its own spoof state and couldn't learn WHEN to cancel. Cancel rate stuck at 0.08 across 6M steps.
- Fix: Added `spoof_counts / 10.0` to obs slot 156 in both GPU and CPU simulators. Now the agent can condition CANCEL on having active spoofs.
- Files: `atsm/core/types.py`, `atsm/training/zoo_training.py`

**GPU GAE episode boundary**
- Problem: The GAE computation didn't zero `last_gae` at episode boundaries within a rollout, corrupting ~2.3% of gradients when `rollout_length > episode_length`.
- Fix: Zero `last_gae` and recompute `next_val` at episode boundaries.
- File: `atsm/training/zoo_training.py`

**Manipulator entropy boost**
- Problem: With `entropy_coeff=0.01` and 6 action types, the policy collapsed to BUY/SELL and never explored SPOOF→CANCEL.
- Fix: Override `entropy_coeff` to 0.05 for manipulator with a warning log.
- File: `atsm/training/zoo_training.py`

**Welford normalizer biased variance**
- Problem: Used population variance (`sum/n`) instead of sample variance (`M2/(n-1)`). Under-estimated variance early in training.
- Fix: Store `_m2` (sum of squared deviations), divide by `n-1` in `normalize()`. Return 0.0 for count < 2.
- File: `atsm/agents/teacher/reward.py`

**Rolling volatility ddof=0**
- Problem: `_compute_rolling_volatility` used `np.std(ddof=0)` (population std) while other stat functions used `ddof=1`.
- Fix: Changed to `np.std(ddof=1)`.
- File: `atsm/agents/base.py`

**Eval summary ddof=0**
- Problem: `compute_evaluation_summary` used `np.std()` without `ddof=1` for Sharpe/Sortino/drawdown std.
- Fix: Added `ddof=1` to all std calls.
- File: `atsm/evaluation/metrics.py`

### GPU Optimization

**Eliminated per-step CPU↔GPU syncs**
- Problem: 5 `.item()` calls per simulator step forced GPU pipeline stalls, cutting utilization to ~30-50%.
- Fix: GPU ring buffers accumulate metrics async. Single bulk `.cpu()` sync at eval intervals only.

**GPU-native PPO update**
- Problem: Rollout data went GPU→CPU numpy→torch→GPU for every PPO update.
- Fix: Added `PPOAgent.update_from_gpu()` that takes GPU tensors directly. GAE computed on GPU.
- Files: `atsm/training/ppo.py`, `atsm/training/zoo_training.py`

### Config Changes

- `zoo_training_steps`: 2M → 5M (MM was still oscillating at 2.5M)
- `zoo_max_steps`: 2.5M → 6M
- `imitation_lr`: 0.0005 → 0.0002 (was overshooting with Dirichlet fix)

### Previous Session Fixes (2026-04-09)

- A-S spread time normalization: raw steps → [0,1] fraction
- RL BUY order placement: below mid → above mid (aggressive cross)
- Noise trader double-sampling: consolidated cancel logic into single roll
- DO_NOTHING cancel_rate inflation removed for non-manipulator agents
- MR hold_time_avg defaults to inf (not 0) to prevent trivial convergence
- MR hardcoded `_MAX_POSITION` replaced with `params.max_position`
- `MeanReversionParams.max_position` field added
- `torch.randint` CUDA generator fix (use `torch.rand` instead)
- W&B graceful fallback on missing API key
- W&B env sourcing added to `train_full.sbatch`
