# Changelog

## 2026-04-16: per-instance manipulator + institutional state (ishan-gpu)

### Context
Job 6415429 crashed at outer-loop iter 0 (~1 hour into HPC run) with `RuntimeError: The size of tensor a (512) must match the size of tensor b (1536) at non-singleton dimension 0` in `ManipulatorState.step()` at `vectorized_agents.py:550`. Stack: `_run_student_episode_gpu` → `env.step` → `_compute_all_agent_actions` → `_compute_rule_based_action` → manipulator branch.

### Root cause — TWO bugs revealed by teacher curriculum bumping cfg.count
1. **Manipulator (crash)**: `ManipulatorState` was constructed with `N=batch_size*cfg.count` (1536) under the assumption that `step()` would be called ONCE per env-step returning all flat actions. Real caller at `_compute_all_agent_actions` loops `cfg.count` times and calls `_compute_rule_based_action` PER instance, each passing `mid` of shape `(batch_size,)` = (512,). At cfg.count=1, N=batch_size and broadcast accidentally worked. At cfg.count>1, broadcast failed. Compounding: per-instance .step() calls advanced `steps_remaining` for ALL N instances every call → 3× faster phase progression than intended.
2. **Institutional (silent dup)**: `_compute_rule_based_action` hardcoded `inst_idx = 0  # simplified — assumes single inst config`. At cfg.count>1, every institutional instance read slot 0 of `_inst_remaining_target` / `_inst_vol_history`, producing identical orders (no crash, semantically wrong).

### Fix (Fix A — minimal diff, semantically correct)
Refactored to per-instance state, matching existing per-instance dispatch pattern.

`atsm/envs/vectorized_market.py`:
1. `__init__` line 142: `_manip_state: ManipulatorState | None` → `_manip_states: list[ManipulatorState]`.
2. `reconfigure` line 276: clear list instead of None-set.
3. `_setup_agent_params` lines 308-322: build `cfg.count` separate `ManipulatorState(N=batch_size, ...)` instances, append to list.
4. `reset` lines 361-362: loop `for ms in self._manip_states: ms.reset()`.
5. `_compute_all_agent_actions` line 564: pass `instance_idx=i` to `_compute_rule_based_action`.
6. `_compute_rule_based_action` line 624: added `instance_idx: int = 0` param. Docstring documents stateful vs stateless agents.
7. Manipulator branch lines 725-734: use `self._manip_states[instance_idx].step(...)`.
8. Institutional branch lines 698-702: `inst_idx = instance_idx` (replaces hardcoded 0).

### Audit of other agents
- **Noise**: stateless `compute_noise_actions(mid, ...)` — SAFE at any cfg.count.
- **MM/Momentum/MR**: pure functions reading `inv = self.inventories[:, agent_idx, asset]` — already per-instance via agent_idx indexing. SAFE.

### Why MM/momentum/MR had no analogous bug
Their state lives in `self.inventories[:, agent_idx, asset]` indexed by global agent_idx (already per-instance). Manipulator + institutional held parallel-slot state structures that the caller never indexed.

### Files
- `atsm/envs/vectorized_market.py` — 8 edit sites
- No test changes (ManipulatorState class API unchanged; only consumer refactored)

### Status
Fix applied locally. Job 6415429 already dead. Next sbatch picks up corrected code.

## 2026-04-16: guard W&B callback against transient failures (ishan-gpu)

### Context
Code review (python-reviewer agent, post wire-callback commit) flagged unguarded `_log_callback` as BLOCKING for multi-day HPC runs. Any `wandb.log` exception (network blip, rate limit, schema mismatch, transient API outage) would propagate up through `train_outer_loop` and kill the run. Fired every iter — first failure terminates entire 7-day job.

### Fix
1. `scripts/train.py` `_log_callback`: wrapped `_wandb.log(metrics)` in try/except. On failure → `logger.warning` + drop metrics, continue.
2. `atsm/training/outer_loop.py` callback invocation site: defence-in-depth try/except around `log_callback({...})`. Survives any caller-supplied callback that doesn't self-guard.

### Why both sides
Callers may pass non-W&B callbacks. Outer-loop guard ensures resilience independent of caller hygiene. Caller-side guard logs the actual W&B exception detail (better for debugging W&B-specific issues).

### Files
- `scripts/train.py` — try/except around `_wandb.log`
- `atsm/training/outer_loop.py` — try/except around `log_callback(...)`

## 2026-04-16: wire W&B per-iter callback (ishan-gpu)

### Context
Job 6415429 W&B run showed System(22) panel only. No Charts panel with training metrics (student_sharpe, teacher_reward, blend_ratio). User confused why only GPU system metrics visible.

### Root cause
`_log_callback` defined at `scripts/train.py:219` but NEVER passed to `train_outer_loop()`. `train_outer_loop` signature had no `log_callback` parameter. Per-iter metrics written to `history` dict only — never flushed to W&B. Only the final summary at `scripts/train.py:262` would reach W&B, firing at run completion (days later).

### Fix
1. `atsm/training/outer_loop.py`:
   - Added `Callable` to `typing` imports.
   - Added `log_callback: Callable[[dict], None] | None = None` param to `train_outer_loop()` signature.
   - Inside outer loop after history.append block, invoke `log_callback({...})` with iteration + all per-iter metrics (sharpe, return, sortino, drawdown, teacher_reward, blend_ratio, warmup_complete).
2. `scripts/train.py`:
   - Pass `log_callback=_log_callback` to `train_outer_loop()` call.

### Effect
Current job 6415429 unaffected (runs old code; System-only W&B for this run). Next run gets live per-iter charts. Iter-level metrics flushed every outer iter → W&B Charts panel populates in real time.

### Files
- `atsm/training/outer_loop.py` — param + call site
- `scripts/train.py` — pass callback

## 2026-04-16: sbatch zoo step cleanup (ishan-gpu)

### Context
Job 6415429 log printed "Training zoo agents to RL v2..." then "Zoo training complete" in 19s. Misleading — D17 config has `rl_enabled=false` for all 4 RL-eligible zoo types, so `train_all_zoo_agents` skipped every config at the `if not config.rl_enabled: continue` gate. Zero checkpoints written. Path mismatch compounded: script saved to `zoo_checkpoints/` but sbatch checked `zoo_checkpoints/atsm-hpc-full/` — skip-branch never fired.

### Root cause
Stale sbatch block from pre-D17 era (when zoo was RL). Rule-based migration updated config + comments in outer block but left Step 1 RL-training invocation + misleading echo intact.

### Fix
`scripts/hpc/train_full.sbatch` Step 1:
1. Commented out `python scripts/train_zoo.py ...` call (no-op under rule-based config, 19s wasted on Python import/config load).
2. Replaced echo with truthful "Skipping zoo RL training — D17 rule-based zoo (rl_enabled=false)".
3. Fixed path bug inside commented block: `--output-dir "$ZOO_DIR"` (was `zoo_checkpoints` — skip-branch would have been dead even with RL).
4. Kept `ZOO_DIR` var — still passed to `train.py --zoo-checkpoints`, `load_zoo_checkpoints` returns `{}`, `VectorizedMarketEnv.trained_zoo_networks` check at line 544 falls to `_compute_rule_based_action`.

### Effect
Current job 6415429 unaffected (running prior version). Next sbatch saves 19s and logs honest state.

### Files
- `scripts/hpc/train_full.sbatch` — Step 1 block rewritten

## 2026-04-16: gpu_batch 1024→512 + dropout disabled (ishan-gpu)

### Context
Job 6408677 OOM'd at first PPO update (~36 min in, iteration 1 outer loop). Error: `CUDA out of memory. Tried to allocate 1.83 GiB. GPU 0 has a total capacity of 44.39 GiB of which 76.25 MiB is free`. Stack ended at `F.dropout(input, p, training, inplace)` inside transformer FFN under bf16 autocast. GPU allocatable on L40S is ~44 GB (not 46 — driver reserves some).

### Root cause
Rollout flattened to `(2500 * 1024, 769)` = 2.56 M rows. With `num_minibatches=16`, each minibatch = 160 k rows through 4 transformer layers (dim_ff=1024). bf16 activations + stored-for-backward copies + dropout mask clones (same size as activation) exceeded budget right at the FFN dropout site.

### Fix
1. `--gpu-batch-size` 1024 → **512** in `scripts/hpc/train_full.sbatch`. Halves rollout buffer (7.6 → 3.8 GB) and per-minibatch activation footprint.
2. `student.dropout` 0.05 → **0.0** in `configs/hpc_full.yaml`. Removes the transient 2× mask tensor at the exact OOM site. RL has implicit regularization via stochastic policy + PPO clip; dropout contribution marginal.

### Expected
Peak VRAM drops ~50% of PPO-update transient, well within 44 GB budget. Training throughput per iter roughly halved (smaller batch), but survives instead of crashing.

### Files
- `scripts/hpc/train_full.sbatch` — `--gpu-batch-size 512` + comment refresh
- `configs/hpc_full.yaml` — `dropout: 0.0`

---

## 2026-04-16: GPU env LRU cache capacity 16 → 5 (ishan-gpu)

### Context
HPC runs were being killed by NYU at ~2.5 hr into outer-loop training. Kill attributed to <50% GPU utilization, but root cause was allocator fragmentation stalls: the teacher explores a wide num_agents distribution and the cache (cap=16) accumulated 10+ distinct env instances × ~1 GB each. With rollout buffers (~7.6 GB), student model + optimizer (~4-6 GB), and LRU at 16 GB, the 46 GB L40S ran tight enough that `cudaMalloc` segment growth blocked the training stream long enough for util to drop below 50%.

### Fix
Drop `_GPU_ENV_CACHE_CAPACITY` 16 → 5. Saves ~11 GB peak memory, eliminates fragmentation stalls. Miss rate rises to ~50% (based on ~10 unique num_agents per 200 iters); each miss is a ~200-500 ms env rebuild. Total extra wall-clock over 30 K iters: ~1 hr (trivial vs the current failure mode).

### Correctness
Zero impact. Cache is pure speed optimization — envs rebuild on miss, reconfigure on hit, produce identical trajectories either way.

### Files
- `atsm/training/outer_loop.py` — `_GPU_ENV_CACHE_CAPACITY: int = 5`
- `tests/unit/test_phase8.py` — updated target_kl assertion

### Validation
- 306/306 unit tests pass.

---

## 2026-04-16: Disable target_kl in hpc config (ishan-gpu)

### Context
After PPO metric-sync batching, the only remaining per-minibatch `.item()` was the `target_kl` early-stop check (gated by `cfg.target_kl is not None`). With `target_kl=0.015` in `configs/hpc_full.yaml`, that's still ~64 syncs per PPO update (16 mb × 4 epochs).

### Fix
Set `target_kl: null` in `configs/hpc_full.yaml`. CleanRL default. Updates remain bounded by `clip_eps=0.2`, which is the primary stability mechanism in clipped-surrogate PPO. Early-stop via KL is a secondary safety net rarely needed when clip_eps is reasonable.

### Result
~64 syncs/update → **1 sync/update** (final terminal `torch.stack(...).cpu().tolist()` only).

### Files
- `configs/hpc_full.yaml`

---

## 2026-04-16: IOC fast-path sync removal (ishan-gpu)

### Context
`VectorizedOrderBook.submit_ioc_order` fast path (uniform offsets) had a surviving `.max().item()` at line 687 that sized the crossing slice dynamically. Forced a GPU→CPU sync every IOC submission. The sibling `submit_limit_order` fast path already used fixed-width `USABLE_LEVELS` + `valid_mask` to avoid this (2026-04-10 D10 fix) — IOC was never updated.

### Fix
Mirror the limit-order pattern: slice `USABLE_LEVELS`-wide, mask unused levels via `level_idx < max_cross_per_env`, multiply through. One extra kernel launch in the ~4× wider elementwise ops, but zero sync.

### Files
- `atsm/envs/vectorized_orderbook.py` — `submit_ioc_order` uniform path.

### Validation
- 104/104 orderbook + vectorized tests pass.

---

## 2026-04-16: PPO metric-sync batching (ishan-gpu)

### Context
NYU HPC kept killing jobs for <50% GPU utilisation. Audit of `atsm/training/ppo.py` found ~256 `.item()` GPU→CPU syncs per PPO update (16 minibatches × 4 epochs × 4 scalars: `approx_kl`, `clip_frac`, `policy_loss`, `value_loss`, `entropy_loss`). Every sync blocks the GPU pipeline waiting for a scalar read; with num_minibatches bumped 8→16 for memory, sync count doubled and util dropped.

### Fix
- Replaced Python float accumulators with 0-d GPU tensors in both `update()` paths (standard + LSTM sequence) and `update_from_gpu()`.
- `policy_loss`, `value_loss`, `entropy_loss`, `clip_frac`, `approx_kl` accumulated via `acc += x.detach()` — no sync.
- Single `torch.stack(...).cpu().tolist()` at end of update → **1 sync per update** instead of ~256.
- KL `.item()` kept only when `cfg.target_kl is not None` (early-stop needs CPU int). With `target_kl=0.015` default, this is ~64 syncs/update (still a 4× reduction). If user sets `target_kl=None`, drops to 1 sync.

### Why
Each `.item()` = 1 CUDA stream sync. 256/update × hundreds of updates/hour = dominant idle source. Accumulating on GPU defers the stall to a single batched sync at the end.

### Files
- `atsm/training/ppo.py` — `update()` lines ~332-536, `update_from_gpu()` lines ~555-664

### Validation
- 13/13 PPO unit tests pass (`pytest tests/unit/ -k ppo`).
- No behaviour change — KL early-stop semantics preserved when `target_kl` is set.

---

## 2026-04-13: GPU env reuse + sync batching (ishan-gpu)

### Context
After the D17 + bf16 fixes, HPC runs still averaged well below NYU's 50% GPU utilisation threshold (12 attempted `atsm_train` jobs, 0 successful). Profiling pinpointed two remaining idle sources in the outer loop:

1. `VectorizedMarketEnv` was rebuilt every outer iteration (`atsm/training/outer_loop.py:285`). Each construction allocates the order book (`agent_resting: (1024, num_agents, 5, 2, 400)`), inventories, price/volume/return histories, price process state (incl. Higham PSD projection + Cholesky), and manipulator state on GPU. At 30K iterations this amounts to tens of thousands of multi-hundred-MB allocation/free cycles, stalling the GPU between episodes.
2. End-of-episode metric aggregation in `_run_student_episode_gpu` called `.item()` six separate times, forcing six independent GPU→CPU syncs per iteration.

### Changes

**1. Env reuse via LRU cache (`atsm/envs/vectorized_price_process.py`, `atsm/envs/vectorized_market.py`, `atsm/training/outer_loop.py`):**
- `VectorizedPriceProcess.reconfigure(drifts, volatilities, correlation_matrix, shocks, seed)` updates base parameters in-place (`.copy_()` into existing `base_drifts`/`base_vols`/`base_corr`). No new tensor allocations; all per-env state buffers (`prices`, `regimes`, `cholesky`, shock state) are preserved.
- `VectorizedMarketEnv.reconfigure(market_config, agent_configs, seed)` validates that `num_agents` and `num_assets` match the cached env (caller routes distinct `num_agents` values to separate cache slots), clears `_manip_agent_indices` / `_manip_state` / EMA weight caches, re-runs `_setup_agent_params()`, calls `price_process.reconfigure(...)`, then `reset()` to zero episode state in-place.
- `atsm/training/outer_loop.py:_get_or_build_gpu_env` maintains an `OrderedDict` keyed on `num_agents` with `_GPU_ENV_CACHE_CAPACITY=5` LRU eviction. First iteration with a given `num_agents` builds a new env; subsequent iterations reconfigure in place. After warm-up this eliminates essentially all env-construction cost.
- Cache capacity bounds worst-case GPU memory overhead at roughly 5 × 1.5 GB = 7.5 GB (max 49 agents × 1024 envs × 5 assets × 2 sides × 400 levels × 4 bytes), well inside the 46 GB L40S budget after the 8 GB student rollout buffer.

**2. Batched end-of-episode sync (`atsm/training/outer_loop.py:_run_student_episode_gpu`):**
- Replaced six sequential `.item()` calls with one `torch.stack([...]).cpu().tolist()` transfer (sharpe / sortino / max_dd / vol / win_rate / return). 5× fewer GPU→CPU sync points per iteration.

**3. GPU utilisation watchdog (`scripts/hpc/train_full.sbatch`):**
- Added a background loop that samples `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total` every 30 s and writes `logs/util_${SLURM_JOB_ID}.log` in CSV. Lets us detect NYU policy violations in the tail of the log and correlate idle windows with training events, rather than waiting for SLURM to kill the job without feedback.
- Watchdog is backgrounded and `trap`-cleaned so training exit (any status) stops the sampler cleanly.

### Expected impact
- Env construction cost amortised: after the first ~5 distinct `num_agents` values are seen, all subsequent iterations pay only a `.copy_()`-level reconfigure cost. This was the single largest idle source in 6165887.
- End-of-episode sync footprint dropped from 6 syncs/iter → 1 sync/iter.
- Combined with the existing D17 rule-based zoo path, the outer loop should now spend the vast majority of wall-clock time inside the student rollout's per-step kernels rather than between-iteration setup.

### Not yet fixed (follow-up)
- Per-step Python-level dispatch inside `VectorizedMarketEnv.step()` still iterates over agents and assets (`_compute_all_agent_actions`, `_submit_agent_orders`, `_get_mid_prices`). This launches many small kernels per step but does not cause between-iteration idle, so it is out of scope for this commit and will be addressed in a dedicated "batched step()" refactor once we see live utilisation numbers from the watchdog.

---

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
