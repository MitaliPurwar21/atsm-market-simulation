# ATSM Project Progress

**Project:** Adversarial Teacher-Student Market Simulation  
**GitHub:** https://github.com/heyy-ishan/Adversial-teacher-student-Market-Simulation  
**Local path:** ~/Downloads/stuffs/NYU_MSDS/Sem_2/RL/Final_Project  
**Active branch:** aadi-zoo-training (Mac) | HPC branch: aadi-hpc-run  
**Target venue:** ICAIF, June deadline | **Also:** NYU RL End-Semester Presentation, Apr 29  

---

## System Overview

4-layer adversarial teacher-student market simulation:

- **Layer 1:** Market engine (5 assets, order book, GBM, regimes, shocks)
- **Layer 2:** Agent zoo (6 types: MarketMaker, Momentum, MeanReversion, Manipulator, Noise, Institutional — rule-based v1 + RL v2 via single `rl_wrapper.py`)
- **Layer 3:** Student (Transformer+LSTM, 895K params, Dirichlet policy, DSR reward)
- **Layer 4:** Teacher (hybrid PPO + BO, ZPD reward, curriculum embedding MLP)

---

## Project History

### Phase 1 — Building from scratch (Sessions 1-3)

Aadi built the original system independently:

- `atsm/market/` — Order book, GBM price process (Ito correction, Higham projection, Cholesky), regime state machine (Bull/Bear/Crisis), shock injection, coordinator. 29 unit tests.
- `atsm/agents/` — 6 rule-based v1 zoo agents: MarketMaker (Avellaneda-Stoikov), MomentumTrader (EMA), MeanReversionTrader (Z-score), Manipulator (spoof-and-trade), NoiseTrader, InstitutionalInvestor (TWAP)
- `atsm/envs/multi_asset_env.py` — Gymnasium env, 769-dim observation, portfolio constraints, corrected DSR reward
- `atsm/student/network.py` — Transformer (3L, 4H, d=128) + LSTM, 844K params
- `atsm/student/ppo.py` — Custom PPO with GAE, NaN guard, gradient clipping
- `atsm/teacher/network.py` — Hybrid discrete/continuous teacher
- `atsm/teacher/teacher.py` — ZPD reward, Welford normalization
- `atsm/train.py` — Outer training loop
- `atsm/evaluation/evaluator.py` — 7 metrics, 9 stress scenarios, 7 baselines
- 59 tests passing

**Key v2 fixes applied during this phase:**
- Teacher action space: continuous rounding → hybrid discrete/continuous (fixes zero-gradient bug)
- DSR: eta=0.05→0.01, B_0=0→1e-6
- Portfolio: simple softmax → 4-constraint iterative clamp-and-rescale
- Drawdown: linear → quadratic with 8% threshold

---

### Phase 2 — First training runs (Sessions 3-5)

| Run | Seed | Iters | Best Sharpe | Mean Sharpe (last 100) |
|---|---|---|---|---|
| V1 (old teacher) | 42 | 5000 | 2.44 | -0.015 |
| V2 (new teacher) | 42 | 5000 | 2.37 | -0.007 |
| V3 (new teacher) | 123 | 10000 | 2.37 | -0.007 |
| No Teacher | 123 | 10000 | 1.38 | +0.054 |

**Key early result:** Teacher beats no-teacher in 6/10 stress scenarios:
- Teacher wins: Normal market, Liquidity withdrawal, Regime cycling, Flash crash, Adversarial targeting, Institutional whale
- No-Teacher wins: Herding crash, Manipulation heavy, Correlated crash, Correlation breakdown

Note: these results are from pre-bugfix code — need reconfirmation with fixed code on HPC.

---

### Phase 3 — Zoo RL agents (Sessions 5-6)

Aadi built 5 individual RL agents — dropped in favor of Ishan's single `rl_wrapper.py`.

---

### Phase 4 — Switch to Ishan's structure (Sessions 6-7)

Ishan built complete rewrite. Merged into main. 232 tests passing. Gate 6 CartPole PASSED.

---

### Phase 5 — Bug fixing (Sessions 7-8)

9 critical bugs fixed. 236 tests passing.

1. ✅ `inner_loop.py` — wrong weights fed to reward
2. ✅ `inner_loop.py` — dual reward computation
3. ✅ `outer_loop.py` — curriculum embedding 64-dim
4. ✅ `checkpointing.py` — DSR state saved
5. ✅ `market_env.py` — empty book fallback
6. ✅ `market_env.py` — price history fix
7. ✅ `orderbook.py` — race condition KeyError
8. ✅ `metrics.py` — Sortino ddof
9. ✅ `zoo_training.py` — false convergence

---

### Phase 6 — Training with fixed code + warmup bug (Sessions 8-9)

- Default training (bugfixed): Sharpe -0.227, 5000 iters — teacher never exited warmup
- Warmup deadlock fixed: threshold 0.2→0.0, added `warmup_max_iters=500`
- Mac OOM at iter ~270 — decided all real runs go to HPC

10. ✅ `warmup_sharpe_threshold` lowered to 0.0
11. ✅ `warmup_max_iters: 500` hard cap added
12. ✅ `TeacherConfig` dataclass updated

---

### Phase 7 — Ishan's GPU branch + merge (Session 10)

**Ishan's additional fixes merged into aadi-zoo-training:**
- Order ID namespace collision, bootstrap obs, BC Dirichlet mean, Welford M2/(n-1)
- GPU GAE zeroes at episode boundaries, ghost order purge, ZOO_OBS_DIM 156→157
- Sortino/eval ddof=1, zoo_training_steps 2M→5M

**Ishan's GPU env (`ishan-gpu`):**
- 2048 parallel envs on L40S, ~117x speedup, real fixed-grid order book
- Integrated via `use_gpu_env=True`, Sharpe=0.743 at iter 20

**212 tests passing. 18 total bugs fixed.**

---

### Phase 8 — HPC setup + GPU utilization fixes (Session 10)

**Ishan's HPC runs were being killed by NYU for <50% GPU utilization.**

Root causes found and fixed (all in `ishan-gpu` branch, Apr 13-16):

- **Cholesky silent fallback** — market was running as 5 uncorrelated GBMs silently. Fixed.
- **D17: Rule-based zoo for training** — RL zoo agents caused 31K tiny GPU forward passes per step (15 agents × 2048 envs). Flipped all zoo agents to rule-based for training. This also permanently resolves MM/Manipulator convergence problem (A-S is analytically optimal, PPO was fighting a losing battle).
- **bf16 autocast in PPO** — halves activation memory, ~2× matmul throughput on L40S
- **PPO metric-sync batching** — 256 GPU→CPU syncs per update → 1 sync
- **IOC sync removal** — hidden `.max().item()` per IOC order eliminated
- **LRU cache capacity 16→5** — prevents memory fragmentation stalls (~11GB freed)
- **`target_kl: null`** — 64 syncs/update → 1
- **GPU util watchdog** added to sbatch — logs GPU utilization every 30s to `logs/util_<JOBID>.log`

**306 tests passing on Ishan's branch after fixes.**

**Aadi's HPC setup (NYU Torch cluster):**
- NetID: at7095, Account: torch_pr_932_general
- Scratch: /scratch/at7095/, Conda: broken (scratch wiped) — using system Python
- Repo: /scratch/at7095/student-teacher, Branch: aadi-hpc-run
- aadi-hpc-run = ishan-gpu rebased + sbatch updated for at7095

---

### Phase 9 — HPC runs + bug fixes (Session 11, Apr 16-17)

**Jobs run and outcomes:**
- Job 6414674 — ran to iter 10 (Sharpe=0.852), cancelled manually
- Job 6418630 — conda env missing (scratch wiped), failed immediately
- Job 6420470 — ran to iter 20 (Sharpe=0.964, warmup complete at iter 19), cancelled to reduce outer_iterations
- Job 6425187 — OOM at BC training with gpu_batch_size=1024
- Job 6427883 — ran with gpu_batch_size=512, killed overnight (RuntimeError: tensor size mismatch in ManipulatorState)
- Job 6444394 — **currently running** on gl056 with all fixes applied

**Bugs fixed this session:**

19. ✅ `PYTHONUNBUFFERED=1` — stdout buffering fixed in sbatch
20. ✅ `warmup_sharpe_threshold: 0.2→0.0` — fixed in configs/hpc_full.yaml (was only fixed in code, not config)
21. ✅ `np.array(recent_configs)` — slow tensor warning in outer_loop.py fixed
22. ✅ `conda env missing` — sbatch updated to use system conda base env
23. ✅ `gpu_batch_size: 1024→512` — fixes OOM during BC training on L40S
24. ✅ `outer_iterations: 30000→5000` — fits 7-day wall time at 1.7 min/iter
25. ✅ `ManipulatorState batch size mismatch` — teacher can set manipulator count>1, causing N=batch*count but mid=(batch,). Fixed by repeating mid and reshaping outputs in vectorized_market.py

**Key observations:**
- GPU utilization is bursty: 22-28% during env stepping, spikes to 98% during PPO updates
- Actual iter speed: ~1.1 min/iter at gpu_batch_size=512 (faster than 1.7 at 1024 due to less memory pressure)
- BC always early-stops at epoch 45/300, val_loss=0.000066 (very consistent)
- Sharpe at iter 10: 0.852-0.886, warmup exits around iter 19-20 with rolling Sharpe ~0.908
- NYU utilization policy (<50%) is a risk — job may get killed. HPC support contact pending.
- System Python works fine — no need to rebuild conda env

**Config changes:**
- `outer_iterations: 30000 → 5000`
- `total_student_steps: 75000000 → 12500000`
- `gpu_batch_size: 1024 → 512` (in sbatch)
- `warmup_sharpe_threshold: 0.2 → 0.0` (in yaml)
- sbatch uses `conda activate base` instead of missing scratch conda env

---

### Phase 10 — Mac CPU runs + ZPD bug discovery + fix (Session 12, Apr 22-25)

#### Mac Results (1000 iters, CPU, seed=42)

| Run | Iters | Final Sharpe (last 100) | Time |
|---|---|---|---|
| PPO Teacher | 1000 | +0.597 | 2.6 hrs |
| No Teacher (fixed market) | 1000 | +0.453 | 77 min |
| Random Teacher | 1000 | -0.237 | 32 min |

**Key finding:** PPO Teacher > No Teacher > Random Teacher — clear curriculum benefit.

Checkpoints saved at:
- `checkpoints/mac-full/atsm-mac-full/final.pt`
- `checkpoints/ablation-no-teacher-fixed/ablation-no-teacher/final.pt`
- `checkpoints/ablation-random-teacher/ablation-random-teacher/final.pt`
- All backed up under `checkpoints/backup/`

#### ZPD Training Collapse Bug (Bug #26)

**Discovered:** 5k iter run (no fix) showed catastrophic collapse:

| Iter | Sharpe |
|------|--------|
| 1000 | +1.276 |
| 2000 | +0.715 |
| 3000 | +0.033 |
| 4000 | -0.940 |
| 5000 | -1.241 |

**Root cause:** In `atsm/agents/teacher/reward.py`, the ZPD difficulty target was:
```python
target = zpd_target_base + zpd_target_slope * training_progress
# = 0.3 + 0.3 * training_progress
```
`training_progress` increases monotonically 0→1 regardless of student performance. So the target kept rising even when the student was degrading — teacher kept generating harder configs the student couldn't learn from. Positive feedback loop: harder configs → worse Sharpe → teacher pushes harder → collapse.

**Fix (Bug #26):** Direct ability-tracking ZPD target in `atsm/agents/teacher/reward.py`:
```python
zpd_margin = zpd_target_base + zpd_target_slope * training_progress
if len(self._sharpe_history) >= 20:
    target = rolling_sharpe + zpd_margin  # tracks student's actual ability
else:
    target = zpd_margin  # burn-in fallback
```
Target now stays just ahead of where student actually is. If student degrades, target drops automatically. Self-correcting by design.

26. ✅ `atsm/agents/teacher/reward.py` — ZPD direct ability tracking (fixes training collapse)

**Validated test cases:**
- Student never improves → low target (easy curriculum) ✅
- Student improves steadily → target rises with it ✅
- Sharpe spike → rolling mean absorbs it, target doesn't permanently inflate ✅
- End of training target reasonable ✅
- 5k simulation: target lower during collapse than recovery ✅

#### Mac Results (5k iters, CPU, seed=42)

| Run | Iters | Final Sharpe (last 100) | Time | Notes |
|---|---|---|---|---|
| PPO Teacher (no fix) | 5000 | -0.043 | ~16 hrs | ZPD bug, collapsed |
| PPO Teacher (ZPD fix) | 5000 | **+1.154** | ~12 hrs | Fixed, stable |
| No Teacher | 5000 | +0.609 | 110 min | Clean run |
| Random Teacher | 5000 | -0.171 | 275 min | Noisy but stable |

#### Full Results Table (all Mac runs)

| Condition | 1k Sharpe | 5k Sharpe | Δ |
|---|---|---|---|
| Random Teacher | -0.237 | -0.171 | +0.066 |
| No Teacher | +0.453 | +0.609 | +0.156 |
| **PPO Teacher (ZPD fix)** | **+0.597** | **+1.154** | **+0.557** |

**Key findings:**
1. PPO Teacher > No Teacher > Random Teacher — consistent ordering at both 1k and 5k
2. PPO Teacher benefits most from longer training (+0.557 improvement with ZPD fix)
3. ZPD fix was essential — without it PPO Teacher collapses to -0.043 at 5k
4. No Teacher is stable and improves with more iterations
5. Random Teacher remains negative — diversity alone insufficient, learned curriculum needed

#### All 5k Checkpoints
- `checkpoints/mac-full-5k-rollback/atsm-mac-full/final.pt` — PPO Teacher 5k (ZPD fix)
- `checkpoints/ablation-no-teacher-5k/ablation-no-teacher/final.pt` — No Teacher 5k
- `checkpoints/ablation-random-teacher-5k/ablation-random-teacher/final.pt` — Random Teacher 5k
- All backed up under `checkpoints/backup/`

---

## Current Training Status

| Run | Status | Sharpe | Notes |
|---|---|---|---|
| Smoke (Mac) | ✅ Done | +0.196 | |
| Default buggy (Mac) | ✅ Done | -0.227 | warmup never exited |
| Default warmup fixed (Mac) | ❌ Killed | — | OOM at iter ~270 |
| HPC Ishan runs | ❌ Killed x3 | — | GPU util <50%, now fixed |
| HPC Aadi Job 6414248 | ❌ Cancelled | — | Missing GPU util fixes |
| HPC Aadi Job 6414674 | ❌ Cancelled | +0.852 (iter 10) | |
| HPC Aadi Job 6420470 | ❌ Cancelled | +0.964 (iter 20) | reduced iters |
| HPC Aadi Job 6425187 | ❌ OOM | — | gpu_batch_size=1024 |
| HPC Aadi Job 6427883 | ❌ Crashed | — | ManipulatorState mismatch |
| Mac PPO Teacher 1k | ✅ Done | +0.597 | |
| Mac No Teacher 1k | ✅ Done | +0.453 | |
| Mac Random Teacher 1k | ✅ Done | -0.237 | |
| Mac PPO Teacher 5k (no fix) | ✅ Done | -0.043 | collapsed |
| Mac PPO Teacher 5k (ZPD fix) | ✅ Done | **+1.154** | |
| Mac No Teacher 5k | ✅ Done | +0.609 | |
| Mac Random Teacher 5k | ✅ Done | -0.171 | |
| **HPC Aadi Job 6444394** | **🔄 Running** | — | **All fixes applied, gl056** |

---

## What Needs to Be Done (In Order)

1. ⬜ **Generate figures** — learning curves (Sharpe over iters, all 3 conditions), comparison table
2. ⬜ **Build slides** — architecture, ZPD fix story, results (4 minimum)
3. ⬜ **Present Apr 29**
4. ⬜ **Post-presentation:** 5 seeds on HPC, full eval (15 baselines, 9 stress scenarios)
5. ⬜ **Statistical tests** — Welch t-test, Cohen's d, PyMC
6. ⬜ **Real data validation** (Binance BTC/ETH/SOL/BNB/ADA)
7. ⬜ **SHAP + ablations** — what market features drive student decisions
8. ⬜ **Ishan's Adaptive-ZPD redesign** — EMA target (α=0.01), tanh gradient, windowed Welford, revert-to-best, vector reward (Sortino+Calmar+regime_coverage) — paper contribution
9. ⬜ **Submit ICAIF June**

---

## HPC Workflow

```bash
# SSH in (fix host key if needed)
ssh-keygen -R login.torch.hpc.nyu.edu
ssh -o KexAlgorithms=curve25519-sha256 at7095@login.torch.hpc.nyu.edu
# Type 'yes' when prompted

# Navigate
cd /scratch/at7095/student-teacher

# Monitor current job
squeue -u at7095
grep -v "WARNING" logs/train_<JOBID>.err | grep -E "Outer iter|BC Epoch|complete|ERROR" | tail -20
tail -3 logs/util_<JOBID>.log   # GPU utilization watchdog

# Check Ishan's jobs
squeue -u ig2671

# Cancel and resubmit
scancel <JOBID>
sbatch scripts/hpc/train_full.sbatch
```

---

## Mac Run Commands

```bash
cd ~/Downloads/stuffs/NYU_MSDS/Sem_2/RL/Final_Project

# PPO Teacher 5k (ZPD fix) — DONE
caffeinate -i env PYTHONUNBUFFERED=1 python scripts/train.py \
    --config configs/mac_full.yaml \
    --device cpu \
    --checkpoint-dir checkpoints/mac-full-5k-rollback \
    --zoo-checkpoints zoo_checkpoints/mac-full \
    --log-level INFO 2>&1 | tee logs/mac_full_5k_rollback.log

# No Teacher 5k — DONE
caffeinate -i env PYTHONUNBUFFERED=1 python scripts/train.py \
    --config configs/ablation_no_teacher_mac.yaml \
    --device cpu \
    --checkpoint-dir checkpoints/ablation-no-teacher-5k \
    --zoo-checkpoints zoo_checkpoints/mac-full \
    --log-level INFO 2>&1 | tee logs/ablation_no_teacher_5k.log

# Random Teacher 5k — DONE
caffeinate -i env PYTHONUNBUFFERED=1 python scripts/train.py \
    --config configs/ablation_random_teacher_mac.yaml \
    --device cpu \
    --checkpoint-dir checkpoints/ablation-random-teacher-5k \
    --zoo-checkpoints zoo_checkpoints/mac-full \
    --log-level INFO 2>&1 | tee logs/ablation_random_teacher_5k.log

# Monitor
grep -E "Outer iter" logs/<logfile>.log | tail -5
```

---

## Key Design Decisions (Paper-Relevant)

- Zoo agents: rule-based for training (D17), RL zoo used only for ablation studies
- Student: Dirichlet policy, portfolio constraints via `project_weights`
- Teacher: hybrid discrete/continuous (8 Categorical + 19 Gaussian), ZPD reward
- GPU env: 512 parallel envs (bf16), fixed-grid order book, one teacher config per outer iter
- Warmup: exits when rolling 20-iter Sharpe > 0.0, or after 500 iters max
- Sortino MAR=0, ddof=1 — document in paper
- All figures: matplotlib/seaborn only, never plotly
- Cite: Toth/Almgren 2005 for market impact, NOT Almgren & Chriss 2001
- Mac is smoke tests only — all paper results from HPC (episode_length=2500)
- outer_iterations reduced to 5000 for presentation; increase to 30K for final paper run

---

## Key Numbers for the Paper

- Mac CPU, seed=42, 5k iters (ZPD fix): PPO Teacher +1.154, No Teacher +0.609, Random -0.171
- Mac CPU, seed=42, 1k iters: PPO Teacher +0.597, No Teacher +0.453, Random -0.237
- Consistent ordering at both scales: PPO Teacher > No Teacher > Random Teacher
- Teacher beats no-teacher: 6/10 scenarios (pre-bugfix, needs HPC reconfirmation)
- Best Sharpe: 2.37 (pre-bugfix), 0.964 at iter 20 (job 6420470, fixed code)
- Warmup exits ~iter 19-20 with rolling Sharpe ~0.908
- Student beats: Buy & Hold, Equal Weight, Risk Parity, Random Policy
- Momentum baseline dominates (+1.028) — acknowledged limitation
- MM and Manipulator RL agents did not converge — rule-based v1 used (D17, analytically justified)
- 212 tests passing (aadi-zoo-training), 306 tests passing (ishan-gpu)
- 26 bugs fixed total

---

## Known Issues / Risks

- **NYU GPU utilization policy** — bursty workload averages ~30-40%, may get killed. Contact HPC support.
- **`test_different_seeds_produce_different_trajectories`** — pre-existing test failure, not related to training. Root cause: RNG seeding doesn't propagate through price process. Low priority.
- **Agent loop bottleneck** — 15 agents processed sequentially in Python loop, keeps GPU at 22-24% between PPO updates. Fix post-presentation by batching agent operations.
- **W&B not configured** — training runs without experiment tracking. Set up with `echo "export WANDB_API_KEY=<key>" > /scratch/at7095/.wandb_env`
- **Single seed** — all Mac runs seed=42. Statistical significance needs 5+ seeds on HPC.
- **warmup=True in logs** — cosmetic logging issue, not functional. Confirmed checkpoint saves warmup_complete=True correctly.

---

## Key Files

```
atsm/training/outer_loop.py              — Main loop, warmup fix, LRU cache, np.array fix
atsm/training/ppo.py                     — bf16 autocast, batched metric sync
atsm/agents/teacher/reward.py            — ZPD direct ability tracking fix (Bug #26)
atsm/agents/teacher/reward_backup.py     — Original reward.py before fix
atsm/envs/vectorized_market.py           — GPU env, reconfigure in-place, manipulator fix
atsm/envs/vectorized_orderbook.py        — Fixed-grid order book, IOC fix
atsm/envs/vectorized_price_process.py    — Cholesky fix, reconfigure
atsm/envs/vectorized_agents.py           — ManipulatorState (N = batch * count)
configs/mac_full.yaml                    — Mac teacher run config (5k iters)
configs/ablation_no_teacher_mac.yaml     — Mac no-teacher config (5k iters)
configs/ablation_random_teacher_mac.yaml — Mac random-teacher config (5k iters)
configs/hpc_full.yaml                    — target_kl=null, gpu_batch=512, 5K iters, warmup=0.0
scripts/hpc/train_full.sbatch            — GPU util watchdog, system conda, PYTHONUNBUFFERED=1
docs/CHANGELOG.md                        — Full fix history (Ishan)
docs/DESIGN_DECISIONS.md                 — All architectural decisions
checkpoints/mac-full-5k-rollback/        — PPO Teacher 5k ZPD fix checkpoint
checkpoints/ablation-no-teacher-5k/      — No Teacher 5k checkpoint
checkpoints/ablation-random-teacher-5k/  — Random Teacher 5k checkpoint
checkpoints/backup/                      — All checkpoint backups
```

---

*Save this file and share with Claude at the start of your next chat.*
