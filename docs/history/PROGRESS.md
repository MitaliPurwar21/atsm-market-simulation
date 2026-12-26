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

## Current Training Status

| Run | Job | Status | Notes |
|---|---|---|---|
| Smoke (Mac) | — | ✅ Done | Sharpe 0.196 |
| Default buggy (Mac) | — | ✅ Done | Sharpe -0.227, warmup never exited |
| Default warmup fixed (Mac OOM) | — | ❌ Killed | OOM at iter ~270 |
| HPC Ishan runs | — | ❌ Killed x3 | GPU util <50%, now fixed |
| HPC Aadi Job 6414248 | — | ❌ Cancelled | Missing GPU util fixes |
| HPC Aadi Job 6414674 | — | ❌ Cancelled | Ran to iter 10, Sharpe=0.852 |
| HPC Aadi Job 6420470 | — | ❌ Cancelled | Ran to iter 20, Sharpe=0.964, reduced iters |
| HPC Aadi Job 6425187 | — | ❌ OOM | gpu_batch_size=1024 too large |
| HPC Aadi Job 6427883 | — | ❌ Crashed | ManipulatorState tensor mismatch |
| **HPC Aadi Job 6444394** | **6444394** | **🔄 Running** | **All fixes applied, gl056** |

---

## What Needs to Be Done (In Order)

1. 🔄 **Monitor Job 6444394** — check every few hours for crashes or utilization kills
2. ⬜ **No-teacher baseline on HPC** once teacher run completes (~6 days)
3. ⬜ **Compare results** — teacher vs no-teacher is core paper contribution
4. ⬜ **Run 3 seeds** (42, 123, 456) — reduced from 5 for presentation deadline
5. ⬜ **Full evaluation** — 15 baselines, 9 stress scenarios
6. ⬜ **Statistical tests** — Welch t-test, Cohen's d, PyMC
7. ⬜ **Generate 8 paper figures**
8. ⬜ **Start slides by Apr 21** regardless of run status
9. ⬜ **Present** — Apr 29
10. ⬜ **Real data validation** (Binance BTC/ETH/SOL/BNB/ADA) — post presentation
11. ⬜ **SHAP + 5 ablations** — post presentation
12. ⬜ **Write paper** (target ICAIF, June deadline)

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

## Key Numbers for the Paper (needs HPC reconfirmation)

- Teacher beats no-teacher: 6/10 scenarios (pre-bugfix)
- Best Sharpe: 2.37 (pre-bugfix), 0.964 at iter 20 (job 6420470, fixed code)
- Warmup exits ~iter 19-20 with rolling Sharpe ~0.908
- Student beats: Buy & Hold, Equal Weight, Risk Parity, Random Policy
- Momentum baseline dominates (+1.028) — acknowledged limitation
- MM and Manipulator RL agents did not converge — rule-based v1 used (D17, analytically justified)
- 212 tests passing (aadi-zoo-training), 306 tests passing (ishan-gpu)
- 25 bugs fixed total

---

## Known Issues / Risks

- **NYU GPU utilization policy** — bursty workload averages ~30-40%, may get killed. Contact HPC support.
- **`test_different_seeds_produce_different_trajectories`** — pre-existing test failure, not related to training. Root cause: RNG seeding doesn't propagate through price process. Low priority.
- **Agent loop bottleneck** — 15 agents processed sequentially in Python loop, keeps GPU at 22-24% between PPO updates. Fix post-presentation by batching agent operations.
- **W&B not configured** — training runs without experiment tracking. Set up with `echo "export WANDB_API_KEY=<key>" > /scratch/at7095/.wandb_env`

---

## Key Files

```
atsm/training/outer_loop.py              — Main loop, warmup fix, LRU cache, np.array fix
atsm/training/ppo.py                     — bf16 autocast, batched metric sync
atsm/envs/vectorized_market.py           — GPU env, reconfigure in-place, manipulator fix
atsm/envs/vectorized_orderbook.py        — Fixed-grid order book, IOC fix
atsm/envs/vectorized_price_process.py    — Cholesky fix, reconfigure
atsm/envs/vectorized_agents.py           — ManipulatorState (N = batch * count)
configs/hpc_full.yaml                    — target_kl=null, gpu_batch=512, 5K iters, warmup=0.0
scripts/hpc/train_full.sbatch            — GPU util watchdog, system conda, PYTHONUNBUFFERED=1
docs/CHANGELOG.md                        — Full fix history (Ishan)
docs/DESIGN_DECISIONS.md                 — All architectural decisions
```
