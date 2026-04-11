# GPU-Vectorized Market Environment — Design Spec

## Overview

Replace the CPU-sequential `MultiAssetMarketEnv` with `VectorizedMarketEnv` — a fully GPU-native market simulation running 2048 parallel environments on a single L40S GPU. Features a real continuous double auction order book with pro-rata matching (CME-style), 15 zoo agents + 1 student, 5 correlated assets, regime switching, and shocks.

**Critical rule:** The GPU version replicates the EXACT same logic, formulas, and agent behavior as the CPU code. Improvements are welcome; simplifications that remove correctness are forbidden.

**Speedup:** ~100x. Currently ~10 sec/episode on CPU → ~0.06 sec/episode effective on GPU (2048 parallel episodes).

---

## 1. Architecture

### New files
- `atsm/envs/vectorized_market.py` — VectorizedMarketEnv (GPU market simulation)
- `atsm/envs/vectorized_orderbook.py` — GPU order book (pro-rata continuous double auction)

### Modified files
- `atsm/training/outer_loop.py` — Use VectorizedMarketEnv for training

### Untouched files
- `atsm/envs/market_env.py` — Kept for CPU evaluation (30 seeds, full L3 event logging)
- `atsm/envs/orderbook.py` — Kept for CPU evaluation
- All agent files in `atsm/agents/zoo/` — Logic replicated in tensor form, originals untouched

---

## 2. Order Book — Real Continuous Double Auction on GPU

### Design

A proper limit order book implemented as GPU tensors. Prices quantized to tick levels (standard exchange practice). Each level stores aggregate quantity. Matching preserves price-level priority. Within a level, fills are allocated pro-rata across resting agents (CME Group Rule 513 matching semantics).

All 4 order types supported: LIMIT, MARKET, IOC, CANCEL.

### What is preserved from the CPU order book
- Continuous double auction: incoming orders match against resting opposite-side orders
- Price-level priority: best prices fill first
- Bid-ask spread emerges from agent quoting behavior
- Market impact: large orders walk the book, receiving worse VWAP at deeper levels
- Limit orders rest until filled or cancelled
- Cancel-and-replace: agents update their quotes each step
- 4 order types: LIMIT, MARKET, IOC, CANCEL
- Fee calculation: VWAP × filled_qty × fee_rate (mathematically exact)

### What differs from the CPU order book
- Within-level allocation: pro-rata (GPU) vs FIFO (CPU). Both are real exchange mechanics — FIFO is NYSE/NASDAQ, pro-rata is CME. Pro-rata is a single GPU multiply; FIFO requires per-order timestamp tracking.
- Per-order tracking: CPU tracks individual orders by ID. GPU tracks aggregate qty per agent per level. The student observes L2 data (aggregate qty per level) and cannot distinguish the two.

### State tensors

```python
GRID_PAD = 100                         # padding for re-centering
TOTAL_LEVELS = 200 + 2 * GRID_PAD     # 400 levels per side

levels: (2048, 5, 2, 400) float32     # aggregate qty per level
                                       # dim2: 0=bids (descending), 1=asks (ascending)
                                       # level 0+offset = best bid/ask (closest to mid)

agent_resting: (2048, 16, 5, 2, 400)  # per-agent contribution at each level
                                       # 15 zoo agents + 1 student = 16 slots
                                       # invariant: sum(agent_resting, dim=1) <= levels

anchor_prices: (2048, 5) float32      # grid center price per env per asset

offsets: (2048, 5) int32              # pointer into padded grid
                                       # re-centering = adjust offset, no data movement
```

Memory: ~432 MB total.

### Price-to-level mapping

```python
# Asks: level 0 = best ask = anchor + 1 tick
ask_level = round((price - anchor) / tick_size) - 1 + offset

# Bids: level 0 = best bid = anchor - 1 tick
bid_level = round((anchor - price) / tick_size) - 1 + offset

# Off-grid orders (level < 0 or >= TOTAL_LEVELS): rejected (qty zeroed)
# Prices rounded to tick BEFORE index computation (matches CPU _round_to_tick)
```

### Matching engine — cumsum scan

**MARKET BUY (qty=Q):**
```python
ask_slice = levels[env, asset, ASK, offset:offset+200]
cumqty = torch.cumsum(ask_slice, dim=-1)
filled = torch.minimum(cumqty, Q)
per_level_fill = torch.diff(filled, prepend=torch.zeros(1))

# VWAP fill price
ask_prices = anchor + (torch.arange(200) + 1) * tick_size
vwap = (per_level_fill * ask_prices).sum() / filled_total.clamp(min=1e-12)

# Pro-rata deduction across all agents resting at consumed levels
ratio = per_level_fill / ask_slice.clamp(min=1e-12)
agent_resting[env, :, asset, ASK, offset:offset+200] *= (1 - ratio)

# Update levels
levels[env, asset, ASK, offset:offset+200] -= per_level_fill

# Fee
fee = vwap * filled_total * fee_rate
```

**LIMIT BUY at price P:** Mask ask levels with price > P before cumsum. Match only levels at or below P. Rest unfilled qty on bid side.

**IOC:** Same as LIMIT matching, discard unfilled remainder.

**CANCEL (cancel-and-replace):** Subtract agent's agent_resting from levels. Submit new orders.

### Re-centering — offset-pointer approach

No physical data movement on re-center. Each env has independent offset (prices drift differently).

```python
# Trigger: abs(current_mid - anchor) > 50 * tick_size
# Action: adjust offset, update anchor
# Physical re-center (torch.roll + zero-fill) only when offset hits padding boundary
# This happens ~once per episode, not per step
```

### Seeding at reset

```python
levels[:, :, BID, offset:offset+10] = ORDERBOOK_SEED_QUANTITY  # 10.0
levels[:, :, ASK, offset:offset+10] = ORDERBOOK_SEED_QUANTITY
# Seed liquidity is "unowned" — agent_resting stays zero for seed levels
# Pro-rata deduction on zero agent_resting is a no-op
```

---

## 3. Price Process

Replicates `FundamentalPriceProcess.step()` exactly. Each of 2048 envs has independent regime.

```python
# Per-env independent Markov regime transitions
regime: (2048,) int                    # 0=BULL, 1=BEAR, 2=CRISIS
regime = categorical_sample(transition_matrix[regime])

# Per-env regime modifiers
drift_mult = REGIME_DRIFT_MULTIPLIER[regime]      # (2048,)
vol_mult = REGIME_VOLATILITY_MULTIPLIER[regime]    # (2048,)

# Per-env correlation + Cholesky (batched, ~0.1ms for 2048 × 5×5)
corr = apply_regime_correlation(base_corr, regime) # (2048, 5, 5)
cholesky = torch.linalg.cholesky(corr)             # (2048, 5, 5)

# Correlated GBM with Ito correction
epsilon = randn(2048, 5)
z = (cholesky @ epsilon.unsqueeze(-1)).squeeze(-1)  # (2048, 5)
eff_drift = base_drift * drift_mult * shock_price_mult
eff_vol = base_vol * vol_mult * shock_vol_mult
prices *= exp((eff_drift - eff_vol**2 / 2) * dt + eff_vol * sqrt(dt) * z)

# Shock manager: shared teacher config, fire at scheduled timesteps
# Two-phase effects: hold at full multiplier, then linear decay to 1.0
```

---

## 4. Agent Pipeline

### Step structure — two passes per agent (matches CPU env loop exactly)

```
All agent actions computed in parallel (GPU, 4 network calls + 2 tensor ops)

Then for each agent in torch.randperm(16):  # random shuffle, all GPU
    Pass 1: CANCEL — subtract agent_resting from levels
    Pass 2: ACT — match crossing orders via cumsum, rest remainder
    
Each pass is a GPU kernel across all 2048 envs.
16 sequential cumsum calls × ~0.1ms = ~1.6ms per step (negligible).
```

### RL path — replicates rl_wrapper.py exactly

**MarketMakerRLNetwork → 4 continuous outputs:**
```python
bid_ticks = abs(tanh(a[:, 0])) * 5.0
ask_ticks = abs(tanh(a[:, 1])) * 5.0
bid_price = clamp(mid - bid_ticks * tick, min=tick)
ask_price = clamp(mid + ask_ticks * tick, min=tick)
bid_size = 10.0 * clamp(sigmoid(a[:, 2]), 0.1, 1.0)
ask_size = 10.0 * clamp(sigmoid(a[:, 3]), 0.1, 1.0)
→ Always 2 LIMIT orders (no inventory gating in RL path)
```

**ZooRLNetwork → action_types=3 (Mom/MR), =6 (Manipulator):**
```python
action_type = Categorical(logits=type_logits).sample()
price = mid + abs(tanh(a[:, 1])) * 5.0 * tick  # BOTH buy and sell (matches code, not docstring)
size = 10.0 * clamp(sigmoid(a[:, 2]), 0.1, 1.0)

# 0=DO_NOTHING, 1=BUY LIMIT, 2=SELL LIMIT
# 3=SPOOF_BUY, 4=SPOOF_SELL, 5=CANCEL_ALL → NO orders emitted
# Spoof/cancel state handled by simulator, not agent (matches rl_wrapper.py:573-577)
```

### Rule-based fallback — replicates each agent's _compute_orders() exactly

**Market Maker (Avellaneda-Stoikov 2008):**
```python
# Volatility from 20 log-returns (needs 21 prices, i.e. prices[-(window+1):])
log_returns = diff(log(prices_hist[:, -21:]))
sigma = std(log_returns, dim=-1, ddof=1).clamp(min=1e-10)

# Time fraction with floor (max(1, T-t)/T, never 0)
time_frac = clamp(episode_length - step, min=1) / episode_length

gamma = base_gamma * (1 + aggressiveness)
reservation = mid - inventory * gamma * sigma**2 * time_frac
spread = gamma * sigma**2 * time_frac + (2/gamma) * log(1 + gamma/kappa)

bid = reservation - spread / 2
ask = reservation + spread / 2
bid = clamp(bid, min=tick_size)              # price floor
ask = clamp(ask, min=bid + tick_size)        # ask always above bid

# 0, 1, or 2 LIMIT orders based on inventory limits
bid_mask = (inventory < max_inventory)
ask_mask = (inventory > -max_inventory)
bid_qty = where(bid_mask, 10.0, 0.0)
ask_qty = where(ask_mask, 10.0, 0.0)
```

**Momentum (EMA crossover):**
```python
# Closed-form EMA via weighted dot product (GPU-parallel, no loop)
# Exact same result as sequential recurrence (verified < 1e-14 error)
fast_val = (precomputed_fast_weights @ prices_hist).squeeze()
slow_val = (precomputed_slow_weights @ prices_hist).squeeze()

signal = (fast_val - slow_val) / slow_val.clamp(min=1e-10)
threshold = base_threshold / (1 + aggressiveness)

buy_mask = (signal > threshold) & (inventory < max_position)
sell_mask = (signal < -threshold) & (inventory > -max_position)

# Size scales with signal strength, asymmetric capacity, floored at 1.0
excess = abs(signal) / threshold
buy_size = clamp(min(BASE * excess, max_position - inventory), min=1.0)
sell_size = clamp(min(BASE * excess, max_position + inventory), min=1.0)

buy_price = mid + tick_size
sell_price = mid - tick_size
```

**Mean Reversion (Z-score):**
```python
rolling_mean = prices_hist[:, -50:].mean(dim=-1)
rolling_std = prices_hist[:, -50:].std(dim=-1, ddof=1).clamp(min=1e-10)

z_score = (mid - rolling_mean) / rolling_std
z_thresh = clamp(base_z * (1 - 0.3 * aggressiveness), min=0.1)  # floor at 0.1

buy_mask = (z_score < -z_thresh) & (inventory < max_position)
sell_mask = (z_score > z_thresh) & (inventory > -max_position)

excess = abs(z_score) - z_thresh
buy_size = clamp(min(BASE * (1 + excess), max_position - inventory), min=1.0)
sell_size = clamp(min(BASE * (1 + excess), max_position + inventory), min=1.0)

buy_price = mid + tick_size
sell_price = mid - tick_size
```

**Manipulator (3-phase state machine):**
```python
# Per-env state
phase: (2048, N_manip) int       # 0=SPOOF, 1=WAIT, 2=TRADE
steps_remaining: (2048, N_manip) # countdown
direction: (2048, N_manip)       # 0=BUY, 1=SELL
# Spoof orders tracked separately from outstanding_orders (matches manipulator.py:192)

steps_remaining -= 1

# SPOOF: LIMIT on spoof side, BUY below mid / SELL above mid (matches manipulator.py:184-189)
spoof_price = where(dir==BUY, mid - randint(3,6)*tick, mid + randint(3,6)*tick)
spoof_size = REAL_TRADE_SIZE * base_spoof_mult * (1 + aggressiveness)

# WAIT: no orders

# TRADE: cancel spoofs (in CANCEL pass), MARKET on opposite side (in ACT pass)
trade_side = where(dir==BUY, SELL, BUY)
trade_size = 20.0

# Phase transitions on countdown expiry
# Flip direction on new cycle
```

**Noise (categorical + lognormal):**
```python
# Probabilities precomputed at init, scaled by aggressiveness, normalized
probs = normalize([nothing/agg, buy*agg, sell*agg, cancel*agg])
action = categorical_sample(probs, rand(2048 * N_noise))

# BUY/SELL: LIMIT order
price = mid + randint(-dev_ticks, dev_ticks+1) * tick  # dev_ticks = int(5 * agg)
price = clamp(price, min=tick_size)
size = clamp(lognormal(mu=2.0, sigma=1.0), min=1.0, max=50.0)

# CANCEL: flag set here, resolved in CANCEL pass (pops oldest from agent_resting)
# Two-phase mechanism: _compute_orders sets flag, cancel_orders reads it
# Cancel pass runs BEFORE order pass (matches env loop: cancel → act)
```

**Institutional (TWAP + vol-adaptive):**
```python
# Per-env state
target_shares: (2048, N_inst)     # random ±sign at reset, scaled by (1+agg)
remaining_target: (2048, N_inst)  # = target - inventory, updated post-fills
vol_history: (2048, N_inst, 20)   # rolling volatility

remaining_steps = episode_length - step
per_step = remaining_target / remaining_steps

# Vol-adaptive pacing (only after warmup: step > 5, matches institutional.py:107)
warmup_done = (step > 5)
current_vol = vol_history[:, :, -1]
avg_vol = vol_history.mean(dim=-1)
vol_high = warmup_done & (avg_vol > 0) & (current_vol > vol_threshold * avg_vol)
per_step = where(vol_high, per_step * 0.5, per_step)

order_mask = abs(per_step) >= 1.0
buy_mask = order_mask & (per_step > 0)
sell_mask = order_mask & (per_step < 0)
order_size = clamp(abs(per_step), min=1.0)
buy_price = mid + tick_size
sell_price = mid - tick_size

# remaining_target updated in post-step pass: remaining_target = target - inventory
# vol_history updated in observation phase (matches institutional.py observe() override)
```

### Agent state tensors

```python
# Shared
inventories: (2048, 16, 5)              # per agent, per asset
agent_resting: (2048, 16, 5, 2, 400)    # order book contributions

# Manipulator-specific
manip_phase: (2048, N_manip)             # 0/1/2
manip_steps_remaining: (2048, N_manip)
manip_direction: (2048, N_manip)         # 0=BUY, 1=SELL
manip_spoof_resting: (2048, N_manip, 5, 2, 400)  # separate from agent_resting

# Noise-specific
noise_cancel_flag: (2048, N_noise) bool  # two-phase cancel mechanism

# Institutional-specific
inst_target_shares: (2048, N_inst)
inst_remaining_target: (2048, N_inst)
inst_vol_history: (2048, N_inst, 20)

# Student-specific
cash: (2048,)
positions: (2048, 5)
portfolio_values: (2048,)
peak_values: (2048,)
prev_weights: (2048, 6)
dsr_A: (2048,)
dsr_B: (2048,)
lstm_state: (h, c) each (2048, 256)
```

---

## 5. Student Pipeline

### Observation (769-dim, matches market_env.py _build_observation exactly)

```
Per-asset (5 × 148 = 740):
  L2 book: top 5 bid/ask price+qty from order book grid  (20)
  Price history: last 50 steps                             (50)
  Volume history: last 50 steps                            (50)
  Log-return history: last 28 steps                        (28)

Global (25):
  Training progress, regime one-hot, fee rate,
  pairwise correlations, portfolio value norm, cash fraction,
  per-asset spreads, volatility estimate, book depth

Opponent (4):
  Order flow imbalance, cancel rate, volume concentration, spread trend
```

### Action (Dirichlet policy, matches transformer.py:279)
```python
concentration = softplus(policy_logits) + 1.0
action = Dirichlet(concentration).sample()         # (2048, 6)
action = clamp(action, 1e-6, 1-1e-6)
action = action / action.sum(dim=-1, keepdim=True)

weights = project_to_simplex(action)               # max 0.30/asset, min 0.05 cash
```

### Weight-to-order (matches _execute_student_action)
```python
for asset in range(5):
    target_value = weights[:, asset] * portfolio_value
    current_value = positions[:, asset] * mid_prices[:, asset]
    delta = target_value - current_value
    trade_mask = abs(delta) > min_trade_value       # 0.5% of portfolio
    # LIMIT BUY at mid+tick or SELL at mid-tick
    # Match via cumsum, update cash and positions from fills
```

### LSTM (truncated BPTT, seq_len=128)
```python
# Detach hidden state every 128 steps
# Gradient checkpointing every 16 steps within each window
# Memory: ~400 MB (vs ~6.4 GB without checkpointing)
```

### Reward (matches reward.py exactly, ordering critical)
```python
R_t = (portfolio_value - prev_value) / prev_value

# DSR: use PREVIOUS A,B for computation, THEN update
A_prev, B_prev = dsr_A, dsr_B
dsr_A = A_prev + eta * (R_t - A_prev)
dsr_B = B_prev + eta * (R_t**2 - B_prev)
denom = clamp(B_prev - A_prev**2, min=DSR_DENOMINATOR_CLAMP)
dsr = (B_prev * (dsr_A - A_prev) - 0.5 * A_prev * (dsr_B - B_prev)) / denom**1.5

turnover = abs(current_weights - prev_weights).sum(dim=-1) * lambda_turnover
drawdown = clamp((peak_value - value) / peak_value - threshold, min=0)**2 * lambda_dd

reward = dsr - turnover - drawdown
```

---

## 6. Outer Loop Integration

```
Per iteration:
1. Build teacher observation (200-dim, from rolling student history)
2. Teacher selects ONE market config (all 2048 envs run same config)
3. VectorizedMarketEnv.reset()
4. Run 2500 steps:
   a. GBM price update (batched, per-env regime)
   b. Build zoo observations (157-dim per agent)
   c. All agent actions in parallel (4 network calls + 2 tensor ops)
   d. For agent in randperm(16): CANCEL pass → ACT pass (sequential per agent, parallel across 2048 envs)
   e. Build student observation (769-dim)
   f. Student forward pass (transformer + LSTM)
   g. Student orders → match
   h. Rewards, update histories
   i. Store in rollout buffer
5. Truncated BPTT: 2500 / 128 = 19 windows
6. GAE + PPO update for student (GPU)
7. Aggregate metrics: mean Sharpe, Sortino, drawdown across 2048 envs
8. Teacher reward + PPO update
```

### Teacher integration (unchanged logic, better signal)

The teacher network, PPO, BO fallback, ZPD reward, warmup, and blend logic are all
untouched. The teacher runs ONCE per outer iteration (not per step) — one forward pass +
one reward computation. It does not need GPU vectorization.

**What changes with 2048 envs:**
- Teacher observation is built from MEAN metrics across 2048 episodes instead of 1
  - `student_sharpe_history.append(mean(sharpe_2048))` — 45x lower variance
  - Per-regime performance: `regime_sharpes[regime].append(mean(sharpe_envs_in_regime))`
  - Per-agent-type difficulty: aggregated across 2048 envs
- ZPD reward receives lower-variance improvement/difficulty signals
- Teacher PPO gradients are more stable (cleaner reward signal)
- Warmup check uses `mean(rolling_sharpe)` — same logic, better estimate

**Teacher observation (200-dim, replicates outer_loop.py _build_teacher_observation):**
```python
teacher_obs = TeacherObservation(
    student_sharpe_history[-20:]       # (20,) — last 20 iteration means
    student_sortino_history[-20:]      # (20,)
    student_drawdown_history[-20:]     # (20,)
    student_winrate_history[-20:]      # (20,)
    student_return_history[-20:]       # (20,)
    student_volatility_history[-20:]   # (20,)
    per_regime_performance             # (9,)  — 3 regimes × {mean, min, max}
    per_agent_difficulty               # (6,)  — Sharpe vs each agent type
    curriculum_embedding               # (64,) — PCA of recent config vectors
    training_progress                  # (1,)  — fraction complete
)
# Total: 20*6 + 9 + 6 + 64 + 1 = 200
```

**Teacher action decode (replicates outer_loop.py _decode_teacher_action):**
```python
# PPO teacher: 8 discrete + 19 continuous actions
action_discrete = teacher_net(teacher_obs)[0][:8]     # agent counts, regime, etc.
action_continuous = teacher_net(teacher_obs)[0][8:27]  # aggressiveness, fees, vol, etc.
# Decoded to MarketConfig + AgentConfigs via validate_and_decode()
```

**Teacher reward (replicates teacher/reward.py TeacherRewardCalculator):**
```python
# ZPD reward = improvement + difficulty + diversity (weighted)
improvement = mean_sharpe_2048 - baseline_sharpe       # did student improve?
target_sharpe = zpd_base + zpd_slope * training_progress
difficulty = exp(-(mean_sharpe_2048 - target)**2 / (2 * sigma**2))  # Gaussian ZPD
diversity = distance(config_vector, recent_configs[-20:])  # are configs diverse?

raw_reward = w_improve * improvement + w_difficulty * difficulty + w_diversity * diversity
# Welford-normalized (M2/(n-1) sample variance)
teacher_reward = normalizer.normalize(raw_reward)
```

**Warmup and blend (unchanged):**
```python
if mean(rolling_sharpe[-20:]) > warmup_sharpe_threshold:
    warmup_complete = True
    blend_ratio += BLEND_INCREMENT  # gradual transition to full teacher control
# During warmup: use easy_config only
# During blend: interpolate(easy_config, teacher_config, blend_ratio)
# After blend=1.0: full teacher control
```

---

## 7. Memory Budget (L40S, 46 GB)

| Component | Size |
|---|---|
| Order book (levels) | 32 MB |
| Agent resting (16 agents) | 400 MB |
| Rollout buffer (2048 × 2500 × 775) | 16 GB |
| Student network + grad checkpointing | 450 MB |
| Zoo networks (4 types) | 33 MB |
| Price/volume/return histories | 5 MB |
| Agent state tensors | 50 MB |
| Gradients + optimizer (Adam) | 50 MB |
| **Total** | **~17 GB** |
| **Headroom** | **29 GB (63%)** |

---

## 8. Event Logging

**Training (GPU):** No event logging. Zero overhead. No agent or reward reads events.

**Evaluation (CPU):** Existing `MultiAssetMarketEnv` with full L3 OrderEvent logging. 30 eval runs on CPU (~30 min total). Complete data for paper figures.

---

## 9. Testing Strategy

1. **Unit parity:** For each component, run identical inputs through CPU and GPU, assert outputs match within float32 tolerance.
2. **Integration parity:** Full episode on both CPU and GPU with same seed. Compare final portfolio values, Sharpe, fill counts.
3. **GBM precision:** Compare 5 episodes float32 GPU vs float64 CPU. Switch prices to float64 only if drift > 1%.
4. **HPC smoke test:** Sanity config (10 iterations) on L40S before full run.

---

## 10. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Grid re-centering bugs | Offset-pointer: no data movement, adjust integer |
| Tensor dimension indexing (bid vs ask) | Constants BID=0, ASK=1. Unit tests per op |
| LSTM state not detached at BPTT boundaries | Explicit detach every 128 steps |
| Pro-rata vs FIFO fill differences | Cite CME Rule 513. Both are real exchange mechanics |
| DSR update ordering | Save A_prev, B_prev before update |
| Float32 GBM precision | Validate against float64 baseline |
| Cancel/act ordering | Two-pass structure per agent matches CPU env loop |
