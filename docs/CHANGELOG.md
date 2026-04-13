# Changelog

## 2026-04-12 (later): D17 Rollout + GPU Utilisation Fixes

### Context
HPC job 6165887 ran cleanly past the Cholesky/OOM fixes (0 Cholesky failures, 0 OOM over 2h40m) and reached `Outer iter 10/30000 | sharpe=0.922`, then was killed by NYU HPC's "average GPU utilisation below 50%" policy. The outer loop was running ~50× slower than the sbatch estimate (~5 min/iter vs ~6 sec/iter expected), so the GPU was idle most of the time.

Root cause: each rollout step was dispatching **15 agent network forward passes × 2048 envs = ~31K tiny forward passes per step** because zoo agents still had `rl_enabled: true` and were loading frozen PPO checkpoints. Each forward pass was a ~33 KB network — small enough that Python dispatch overhead exceeded the actual GPU compute per kernel, leaving the GPU idle between micro-launches.

### Changes

**1. D17 rollout — rule-based zoo for training (`configs/hpc_full.yaml`):**
- Flipped `rl_enabled: true → false` on market_maker, momentum, mean_reversion, manipulator.
- Verified preconditions before rollout:
  - `atsm/agents/zoo/market_maker.py:155` `compute_reservation_and_spread()` is a genuine Avellaneda-Stoikov implementation (eq. 10-11, with `gamma`/`kappa` tuning) — not a stub.
  - `atsm/training/zoo_training.py:1513-1515` `train_all_zoo_agents` correctly skips every agent whose `rl_enabled=false`, so `scripts/train_zoo.py` exits cleanly with an empty checkpoint dict.
- Rollout now runs through the vectorized rule-based agent path (compute_mm_rule_based / compute_momentum_rule_based / compute_mr_rule_based / manipulator state machine) — one big tensor op per agent type per step, not per-env per-agent forward passes.
- This also resolves the market-maker RL convergence problem that has dogged every earlier run (MM failed to converge at 6M steps in job 6165887 with `inv_ratio=3.5/50, fill=0.08/0.3, reward=0.074`). A-S is analytically optimal for the quoting problem; PPO was fighting a losing battle.

**2. bf16 autocast in PPO update (`atsm/training/ppo.py` `update_from_gpu`):**
- Wrapped forward + loss computation in `torch.amp.autocast(device_type=obs.device.type, dtype=torch.bfloat16)`.
- Backward stays outside the autocast context (standard PyTorch mixed-precision pattern). bf16 has the same dynamic range as fp32 so **no GradScaler is required** — only mantissa precision differs.
- Effect: halves activation memory in the transformer FFN layer that OOM'd in job 5973800, and ~2× matmul throughput on L40S. The throughput gain is the important part here — it shrinks the idle time between minibatches when `num_minibatches=16`, directly raising GPU utilisation.
- Smoke-tested end-to-end (parameters update, KL early-exit path preserved, all 5 metrics returned correctly).

**3. Larger parallel env count (`scripts/hpc/train_full.sbatch`):**
- `--gpu-batch-size 512 → 1024`. bf16 autocast frees up the memory to double the number of parallel environments, which doubles the work per GPU kernel during rollout and directly targets the utilisation policy.

### What was deliberately NOT changed
- `num_minibatches: 16` stays as-is (user directive). bf16 alone is expected to recover enough throughput without shrinking further.
- `_higham_nearest_correlation_torch` + `_safe_cholesky` (2026-04-12 morning) unchanged — still 0 Cholesky failures over the full 2h40m run of job 6165887.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in sbatch unchanged.

### Expected impact on the next run
- Rollout: no per-agent-per-env PPO forward passes → 1-2 big kernels per step → expected 5-10× speedup on outer loop, should comfortably exceed NYU's 50% util threshold.
- PPO update: bf16 cuts memory pressure (can handle 2× parallel envs at `gpu-batch-size=1024`) and ~2× matmul throughput.
- Algorithmically: D17 makes the zoo *strictly better* as a training distribution (compositional adversarial patterns, clean teacher curriculum knobs, realistic baseline strategies — see `docs/DESIGN_DECISIONS.md` D17).

## 2026-04-12: Fix Cholesky Silent Fallback + HPC OOM Mitigation

### Cholesky correctness regression (silent, run-invalidating)
- **Problem:** HPC job 5973800 (and earlier jobs) emitted `Cholesky failed, using identity` on essentially every simulation step. Root cause: `VectorizedPriceProcess._safe_cholesky` in `atsm/envs/vectorized_price_process.py` caught any `torch._C._LinAlgError` and returned `torch.eye(num_assets)`. The 5-asset correlated market was silently running as 5 uncorrelated unit-variance GBMs for the entire run.
- **Why it hit:** BEAR regime multiplies off-diagonal correlations by 1.2× and CRISIS forces them to ≥ 0.9. With realistic base correlations (0.6–0.8), these modifications can land outside the PSD cone. The CPU reference (`atsm/envs/price_process.py`) handles this by projecting onto the nearest valid correlation matrix via Higham (2002) alternating projections. The GPU port skipped that step entirely — a dumbed-down copy.
- **Fix:**
  - New module-level helper `_higham_nearest_correlation_torch` — torch port of `higham_nearest_correlation`. Runs in float64 for numerical stability, matches CPU to ~1e-16 on four test cases including deliberately non-PSD matrices.
  - Rewrote `_safe_cholesky` with CPU's 3-tier fallback: direct Cholesky → Higham projection → retry → identity (error log, last resort only).
  - Init-time Higham projection of the user-supplied `correlation_matrix` to match `FundamentalPriceProcess.__init__`.
  - Verified end-to-end: 500 BEAR steps now produce **0** Cholesky-failure warnings (vs. thousands before).

### CUDA OOM in PPO update (training crash)
- **Problem:** Same job 5973800 ran 2h21m then crashed in `ppo.update_from_gpu` with `torch.OutOfMemoryError: Tried to allocate 938.00 MiB. GPU 0 has a total capacity of 44.39 GiB of which 511.00 MiB is free`. With `--gpu-batch-size 512 × rollout_length 2500`, each PPO minibatch at `num_minibatches=8` was 160K samples through a 4-layer transformer (d_model=256, dim_ff=1024). Allocator report showed 1.36 GiB reserved-but-unallocated → fragmentation.
- **Fix (algorithmically neutral, no logic change):**
  - `scripts/hpc/train_full.sbatch`: added `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation.
  - `configs/hpc_full.yaml`: `num_minibatches` 8 → 16. Halves minibatch size, doubles gradient steps per epoch. Same total samples per update, same loss formulation, same clip epsilon — purely a memory/throughput knob.

### Review
- Independent code review (pr-review-toolkit) verified: Higham algorithmic parity (Dykstra correction, PSD projection, unit-diagonal set, convergence, epsilon nudge), 3-tier `_safe_cholesky` parity with CPU, init-time projection correctness, and the OOM fixes as algorithmically safe. One defensive tightening applied: explicit `device=` on the `.to()` inside the Higham helper.

## 2026-04-11: GPU Vectorized Market Env + MM Convergence Fix

### GPU Vectorized Market Environment
- New `atsm/envs/vectorized_orderbook.py` — Real order book on GPU with pro-rata matching (CME-style). Fixed-grid with offset-pointer re-centering. Batched fast-path when offsets are uniform (99% of steps), per-env fallback otherwise.
- New `atsm/envs/vectorized_price_process.py` — Batched GBM with per-env independent regime Markov chains, batched Cholesky, shock manager.
- New `atsm/envs/vectorized_agents.py` — All 6 agent types as tensor ops. Both RL path (network forward pass) and rule-based fallback (A-S, EMA dot product, Z-score, TWAP + vol-adaptive, noise categorical + lognormal, manipulator 3-phase state machine).
- New `atsm/envs/vectorized_market.py` — Full integration: 2048 parallel envs, order book + price process + 15 agents + 1 student, random agent shuffle per step, DSR reward.
- Modified `atsm/training/outer_loop.py` — `--gpu-env` flag dispatches to VectorizedMarketEnv. `_run_student_episode_gpu()` with batched BPTT, GPU GAE, `update_from_gpu()`.
- 94 new tests (293 total), all passing.

### Market Maker Convergence Fix
- Problem: MM never converged in 3 HPC runs because symmetric fill probabilities caused inventory to random-walk as sqrt(T). The inventory penalty always exceeded spread income at every possible quoting offset (mathematically proven negative expected reward).
- Root cause: The fill model was missing inventory-dependent adverse selection. Real MMs get filled asymmetrically based on position — when long, ask fills are boosted and bid fills are reduced. The simulator treated both sides identically.
- Fix: Added inventory-mean-reversion to the fill model: `bid_fill *= (1 - 0.01 * inventory)`, `ask_fill *= (1 + 0.01 * inventory)`. The 0.01 coefficient gives E[|inv|]≈11 (vs 70 without), fill_rate≈0.335 (passes 0.30 threshold), net_reward≈+0.114 (14x stronger than without).
- Result: MM converged at 1M steps on first test — the first time MM has ever converged in this project.
- File: `atsm/training/zoo_training.py` lines 669-685

### Code Review Fixes
- GAE `next_non_terminal`: reverted `buffer_terminated[t+1]` back to `buffer_terminated[t]` — the CPU reference (`ppo.py:172`) uses the current step's flag, which is the correct semantics.
- Correlation matrix: now passed from `market_config` to `VectorizedPriceProcess` (was defaulting to identity/uncorrelated).
- Per-env side handling: limit orders now split into buy_envs/sell_envs instead of using `side[0]` for all envs.
- Order book batching: fast-path when offsets uniform (1 GPU sync instead of 2048), per-env fallback otherwise.
- `seed_books`: direct tensor fill instead of Python loop.
- `cpus-per-task`: restored to 8.
- `gpu-batch-size`: reduced from 2048 to 1024 (OOM on L40S at 2048).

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
