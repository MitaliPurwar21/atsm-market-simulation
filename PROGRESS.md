# ATSM Project Progress

**Project:** Adversarial Teacher-Student Market Simulation  
**GitHub:** https://github.com/heyy-ishan/Adversial-teacher-student-Market-Simulation  
**Local path:** ~/Downloads/stuffs/NYU_MSDS/Sem_2/RL/Final_Project  
**Active branch:** aadi-zoo-training (synced with main)  
**Target venue:** ICAIF, June deadline  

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

Aadi built 5 individual RL agents:
- market_maker_rl.py — obs=155, action=Box(3)
- momentum_rl.py — obs=155, action=Box(2)
- mean_reversion_rl.py — obs=155, action=Box(2)
- manipulator_rl.py — obs=157, action=Box(4), LSTM
- institutional_rl.py — obs=159, action=Box(2)
- scripts/train_zoo.py — sequential training orchestrator

**Decision:** Dropped all of these in favor of Ishan's single `rl_wrapper.py` (shared network, reward differentiates behavior — cleaner design, aligns with master plan).

---

### Phase 4 — Switch to Ishan's structure (Sessions 6-7)

Ishan built a complete rewrite independently on his branch, following the master plan strictly:

- `atsm/core/` — types, interfaces, constants, registry
- `atsm/envs/` — orderbook, price_process, market_env, wrappers
- `atsm/agents/` — all zoo agents, student transformer, teacher PPO+BO
- `atsm/training/` — PPO, imitation, inner/outer loops, zoo training
- `atsm/evaluation/` — 15 baselines, 9 stress, statistical tests
- `atsm/viz/` — 8 paper figures
- `configs/` — default, smoke, HPC, ablations
- `scripts/` — train, evaluate, visualize, SLURM
- 232 tests passing
- Gate 6 CartPole PASSED

**Ishan's branch merged into main. Aadi's individual zoo RL files dropped.**  
All subsequent work is on top of Ishan's structure.

---

### Phase 5 — Bug fixing (Sessions 7-8)

Aadi fixed:
- Orderbook race condition (KeyError in cancel_order)
- Zoo training false convergence (require 500 PPO updates before eval)
- Vectorized GPU zoo simulator
- Manipulator 6-action space

Teammate code review found 11 bugs. All 9 critical/high fixed:

1. ✅ `inner_loop.py` — wrong weights fed to reward (now uses projected weights)
2. ✅ `inner_loop.py` — dual reward computation fixed (uses env reward directly)
3. ✅ `outer_loop.py` — curriculum embedding now uses trained MLP (64-dim, was 54-dim)
4. ✅ `checkpointing.py` — DSR state saved (dsr_A, dsr_B, peak_value)
5. ✅ `market_env.py` — empty book uses last_trade_price not GBM
6. ✅ `market_env.py` — price history uses market mid prices not fundamentals
7. ✅ `orderbook.py` — race condition KeyError fixed
8. ✅ `metrics.py` — Sortino uses population divisor (n not n-1)
9. ✅ `zoo_training.py` — false convergence fixed, 500 PPO updates before eval

---

### Phase 6 — Training with fixed code + warmup bug (Sessions 8-9)

**Completed:**
- 236 tests passing
- Zoo RL training: 4 agents trained (500K steps each, none converged but RL policies ready)
- Smoke test: Sharpe 0.196, 5 iterations ✅
- Default training (bugfixed): Sharpe -0.227, 5000 iterations, 6.9 hours ✅

**Warmup deadlock bug found and fixed (Session 9):**

The -0.227 run had `warmup=True` for all 5000 iterations. During warmup the teacher is completely idle — student trains on fixed easy config only (2 market makers, 3 noise traders, low vol, no shocks), teacher network never updates. Exit condition was rolling 20-iter Sharpe > 0.2, but student average was -0.227 so it never triggered. The "with teacher" run was functionally identical to "no teacher". The core paper contribution was never actually being tested.

10. ✅ `outer_loop.py` + `configs/default.yaml` — lowered `warmup_sharpe_threshold` from 0.2 to 0.0
11. ✅ `outer_loop.py` — added `warmup_max_iters` hard cap: force-exits warmup after 500 iters regardless of Sharpe
12. ✅ `atsm/core/types.py` — added `warmup_max_iters: int = 500` field to `TeacherConfig` dataclass

**Warmup fix confirmed working:** Test run showed warmup exited at iter 19 (rolling Sharpe=0.288), blend ramped 0→1 by iter 40, teacher fully active from iter ~40 onward.

**Mac memory issue (Session 9):**

After warmup exits, teacher generates large populations (up to 48 agents vs 8 during warmup). Mac 16GB RAM ran out (~26MB free), iteration time degraded from ~2min to 2 hours per 10 iters. Run killed at iter ~270.

**Decision: All full training runs to be done on HPC (NYU Greene cluster).** Mac is for smoke tests and debugging only.

---

### Phase 7 — Ishan's new branches + merge (Session 10)

**Ishan pushed two new branches:**

**`ishan` branch** — 6 additional bug fixes on top of existing code:
- Order ID namespace collision: agent IDs now start at 10M+, reset per episode
- Bootstrap obs fix: uses next_obs (not pre-step obs) on episode truncation
- BC trains with Dirichlet mean (softplus+1) instead of softmax
- CPU manipulator reward: captures action before agent.act() overwrites it
- Spoof count added to zoo observation (ZOO_OBS_DIM 156→157)
- GPU GAE zeroes last_gae at episode boundaries
- Manipulator entropy_coeff overridden to 0.05
- Welford normalizer uses proper M2/(n-1) sample variance
- Rolling volatility uses ddof=1
- Eval summary uses ddof=1 for all std calculations
- Ghost order purge in cancel_order (improved over Aadi's simple fix)
- zoo_training_steps 2M→5M, zoo_max_steps 2.5M→6M

**`ishan-gpu` branch** — GPU-vectorized market env (brand new):
- `vectorized_market.py`, `vectorized_orderbook.py`, `vectorized_price_process.py`, `vectorized_agents.py`
- 2048 parallel envs on L40S GPU (46GB VRAM)
- ~117x speedup vs single-env CPU
- Real order book preserved (fixed-grid, not probabilistic fills)
- Fully integrated into `outer_loop.py` via `use_gpu_env=True` flag
- Already showing Sharpe=0.743 at iteration 20 on HPC
- 15 documented design decisions in `docs/DESIGN_DECISIONS.md`
- HPC run currently in progress

**Note:** `ishan-gpu` still has `warmup_sharpe_threshold: 0.2` — may not be an issue with 2048-env averaging (Sharpe is much more stable, likely crosses 0.2 quickly). Monitor his HPC log for `Warmup complete at iteration X`.

**Merge done (Session 10):**
- Merged `origin/ishan` into `aadi-zoo-training`
- Resolved `orderbook.py` conflict — took Ishan's ghost order purge (strictly better)
- Fixed `metrics.py` Sortino ddof missed in merge (line 73: `len(returns)` → `len(returns) - 1`)
- Added `.spyproject/` and `*.backup` to `.gitignore`
- **212 tests passing** ✅
- All changes pushed to remote

**Total bugs fixed: 18** (9 original + 3 warmup/session9 + 6 Ishan's ishan branch)

---

## Current Training Status

| Run | Config | Iters | Sharpe | Time | Status |
|---|---|---|---|---|---|
| Smoke | smoke.yaml | 5 | 0.196 | 13s | ✅ Done |
| Default (buggy, warmup never exited) | default.yaml | 5000 | -0.227 | 6.9h | ✅ Done |
| Default (warmup fixed, Mac OOM) | default.yaml | ~270 | n/a | killed | ❌ Killed |
| HPC full (Ishan, ishan-gpu branch) | hpc_full.yaml | in progress | 0.743@iter20 | running | 🔄 Running |
| Zoo RL | zoo_training | 500K/agent | none converged | ~2h | ✅ Done |

---

## What Needs to Be Done (In Order)

1. 🔄 **Monitor Ishan's HPC run** — check `Warmup complete` appears early, share log when done
2. ⬜ **Decide on merge strategy** — merge `ishan-gpu` into `aadi-zoo-training` once HPC confirms it works, applying warmup fix on top
3. ⬜ **No-teacher baseline on HPC:** `sbatch scripts/hpc/train.sh --config configs/ablation_no_teacher.yaml`
4. ⬜ **Compare results** — teacher vs no-teacher is the core paper contribution
5. ⬜ **Run 5 seeds** (42, 123, 456, 789, 1024) for statistical significance
6. ⬜ **Full evaluation:** `WANDB_MODE=offline PYTHONPATH=. python3 scripts/evaluate.py --config configs/hpc_full.yaml --checkpoint checkpoints/atsm-hpc-full/final.pt`
7. ⬜ **Statistical tests** — Welch t-test, Cohen's d, PyMC
8. ⬜ **Generate 8 paper figures:** `PYTHONPATH=. python3 scripts/visualize.py`
9. ⬜ **Real data validation** (Binance BTC/ETH/SOL/BNB/ADA)
10. ⬜ **SHAP + 5 ablations**
11. ⬜ **Write paper** (target ICAIF, June deadline)

---

## Key Design Decisions (Paper-Relevant)

- Zoo RL: single `rl_wrapper.py` shared network, reward differentiates behavior (Ishan's design)
- Student: Dirichlet policy (not softmax), portfolio constraints via `project_weights`
- Teacher: hybrid discrete/continuous (8 Categorical + 19 Gaussian), ZPD reward
- Warmup: exits when rolling 20-iter Sharpe > 0.0, or after 500 iters max (whichever first)
- GPU env: 2048 parallel envs, fixed-grid order book, one teacher config per outer iter (D6)
- Sortino MAR=0, ddof=1 (sample std) — document in paper
- All figures: matplotlib/seaborn only, never plotly
- Cite: Toth/Almgren 2005 for market impact, NOT Almgren & Chriss 2001
- Mac is for smoke tests only — all paper results from HPC (episode_length=2500)

---

## Key Numbers for the Paper (Pre-bugfix, needs reconfirmation on HPC)

- Teacher beats no-teacher: 6/10 scenarios
- Best Sharpe achieved: 2.37 (pre-bugfix), 0.743 at iter 20 (Ishan HPC, ishan-gpu)
- Student beats: Buy & Hold, Equal Weight, Risk Parity, Random Policy
- Momentum baseline still dominates (+1.028) — acknowledged limitation
- 212 tests passing
- 18 bugs found and fixed total

---

## Key Files

```
atsm/core/types.py                  — All dataclasses including TeacherConfig
atsm/core/constants.py              — All constants
atsm/agents/zoo/rl_wrapper.py       — Zoo RL v2
atsm/agents/student/transformer.py  — Student network
atsm/agents/teacher/ppo_teacher.py  — Teacher network
atsm/training/outer_loop.py         — Main training loop (warmup fix applied)
atsm/envs/vectorized_market.py      — GPU vectorized env (ishan-gpu branch)
scripts/train.py                    — Training CLI
scripts/hpc/                        — SLURM scripts for HPC
configs/default.yaml                — Mac debug config (warmup fixed)
configs/hpc_full.yaml               — HPC full config (episode_length=2500)
configs/ablation_no_teacher.yaml    — No-teacher baseline
docs/DESIGN_DECISIONS.md            — GPU env design decisions (ishan-gpu)
```

---

## Key Commands

```bash
# Activate venv
source venv/bin/activate

# Run tests
PYTHONPATH=. python3 -m pytest tests/unit/ -q --timeout=30

# Smoke test (Mac only)
WANDB_MODE=offline PYTHONPATH=. python3 scripts/train.py --config configs/smoke.yaml

# Full training — HPC only
sbatch scripts/hpc/train.sh --config configs/hpc_full.yaml
sbatch scripts/hpc/train.sh --config configs/ablation_no_teacher.yaml

# Check HPC progress
grep "Outer iter\|Warmup complete" <hpc_log> | head -50

# Evaluate
WANDB_MODE=offline PYTHONPATH=. python3 scripts/evaluate.py --config configs/hpc_full.yaml --checkpoint checkpoints/atsm-hpc-full/final.pt

# Visualize
PYTHONPATH=. python3 scripts/visualize.py
```
