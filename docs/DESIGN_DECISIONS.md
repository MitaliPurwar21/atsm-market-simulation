# GPU Vectorized Market Environment — Design Decisions

Decisions made during brainstorming for the full GPU vectorization of the outer loop market environment. Each decision includes what was chosen, what alternatives were considered, and why.

## 2026-04-10

### D1: Order Book Type — Fixed-Grid on GPU
- **Chosen:** Fixed-grid order book with prices quantized to tick levels. Each level stores aggregate quantity (not individual orders). Shape: `(batch_size, num_assets, 2_sides, num_levels)`.
- **Alternative:** Real SortedDict+deque order book (current CPU implementation). Cannot be vectorized on GPU due to variable-length structures and sequential matching.
- **Alternative:** Probabilistic fill model (like VectorizedZooSimulator). Faster but loses the paper's novelty claim of a "real limit order book."
- **Why:** Fixed-grid preserves price-level priority, bid-ask spreads from agent behavior, and realistic slippage. Matching via `cumsum` scan is fully GPU-parallelizable. The loss of per-order FIFO within a level is standard in microstructure literature (Cont et al. 2010).

### D2: Order Types — All 4 Supported
- **Chosen:** LIMIT, MARKET, IOC, CANCEL — all supported on GPU.
- **Alternative:** Only LIMIT + MARKET + CANCEL (covers what agents actually use).
- **Why:** More realistic. Real exchanges support IOC. Small marginal implementation cost since the matching engine handles all types via the same `cumsum` scan with different post-match behavior.

### D3: Event Logging — Option C (GPU training, CPU evaluation)
- **Chosen:** No event logging during GPU training. Full L3 event logging during evaluation using the existing CPU `MultiAssetMarketEnv`.
- **Alternative A:** Full event logging on GPU in pre-allocated tensors. Wastes ~3-8 GB GPU memory on data never read during training.
- **Alternative B:** Aggregate metrics on GPU + ring buffer for eval. Loses events (only keeps last 1000 out of ~50K per episode), incomplete for paper figures.
- **Why:** Training is 99%+ of compute time — no agent or reward reads event logs. Evaluation runs 30 times at the end (~30 min on CPU) and needs complete L3 data for paper figures. Option C gives full fidelity where it matters and zero overhead where it doesn't.

### D4: Batch Size — 2048 Parallel Environments
- **Chosen:** 2048 envs on L40S (46 GB VRAM).
- **Memory estimate:** ~14 GB total (student activations 2 GB, PPO buffer 8 GB, gradients 4 GB, order books + agent state negligible). Leaves ~32 GB headroom.
- **Alternative:** 1024 (leaves half GPU idle), 4096 (PPO minibatches too large, diminishing returns).
- **Why:** Sweet spot for PPO variance reduction (Schulman 2017). 2048 episodes per iteration gives low-variance gradients. Effective speedup ~117x vs current single-env CPU (0.085 sec/episode vs 10 sec).

### D5: LSTM Training — Truncated BPTT (seq_len=128)
- **Chosen:** Keep truncated BPTT with `seq_len=128`, batched across 2048 envs. Each chunk: `(2048, 128, obs_dim)`.
- **Alternative:** Full BPTT through 2500 steps. Would use ~10 GB for LSTM states alone, risk vanishing gradients, and waste compute on near-zero gradient contributions beyond the 333-step discount horizon (`gamma=0.997`).
- **Why:** 128 steps captures regime transitions (~500 step intervals). `2048 × 128 = 262K` transitions per chunk gives much lower variance than current `1 × 128`. Already proven (Sharpe=0.743 at iteration 20 on HPC).

### D6: Teacher Strategy — One Config for All 2048 Envs
- **Chosen:** Teacher selects one market config per outer iteration. All 2048 envs run the same config.
- **Alternative:** Per-env configs (teacher picks 2048 different difficulties). Noisy curriculum signal, hard for teacher to learn from.
- **Why:** Clean ZPD signal — 2048 runs at the same difficulty gives statistically robust performance measurement (std/sqrt(2048) = ~45x lower variance). Matches the ZPD reward design which needs fixed difficulty to compute "was this the right boundary?"

### D7: Zoo Agent Inference — Batched Per-Type (4 Forward Passes)
- **Chosen:** Each agent type uses its own network. All agents of the same type are batched into one forward pass. 4 network calls + 2 tensor ops per step.
- **Alternative A:** 15 individual forward passes (one per agent). Wastes ~110μs per step in kernel launch overhead.
- **Alternative B:** Single merged network with type-based masking. Incompatible output heads (MM has 4 continuous, others have discrete+continuous). Adds complexity for no benefit.
- **Why:** Same-type agents share weights (trained from same checkpoint). Batching is free — `network(6144, obs_dim)` is barely slower than `network(2048, obs_dim)`. Noise and Institutional stay rule-based as pure tensor ops (no network needed).

### D8: Agent Ordering — Random Shuffle Per Step (All GPU)
- **Chosen:** Compute all 15 agents' actions simultaneously (4 batched forward passes on GPU). Then submit orders to the GPU order book in a random permutation (`torch.randperm(15)`), matching one agent at a time. Each matching op is a GPU `cumsum` across all 2048 envs.
- **Alternative A:** Fixed sequential waves (MM → Momentum → MR → Manip → Noise → Inst → Student). Simpler but gives MM a structural speed advantage every step.
- **Alternative B:** True simultaneous with pro-rata fill allocation. Fully parallel matching but changes microstructure dynamics vs the CPU baseline.
- **Why:** Matches real exchange behavior (no persistent speed advantage) and matches the existing CPU simulation (`market_env.py` shuffles agent order every step). The 15 sequential GPU `cumsum` calls add ~1.5ms/step — negligible vs the ~50ms/step for network forward passes.

### D9: Grid Levels — 200 Per Side + Re-centering
- **Chosen:** 200 price levels per side (bid/ask) instead of 100. Re-center grid when mid-price drifts beyond level 50 from center via `torch.roll` + zero-fill.
- **Why:** Architect review identified that 100 levels overflows within one episode (0.2% vol × 1000 steps = ~600 ticks drift). 200 levels + re-centering handles this. Memory: 16 MB (negligible). Re-centering cost: one `torch.roll` per env, cheap.

### D10: Independent Regime Per Env
- **Chosen:** Each of the 2048 envs has its own independent regime state and Markov transitions. Batched Cholesky: `torch.linalg.cholesky` on (2048, 5, 5) — single GPU kernel, ~0.1ms.
- **Rejected:** Shared regime across all envs. Would make all 2048 episodes experience bull→bear transitions at the same step, reducing sample diversity. The "savings" of one Cholesky vs 2048 is negligible for 5×5 matrices.
- **Why:** 2048 independent regime paths gives genuinely diverse training data. The student sees varied regime timing across the batch, improving generalization.

### D11: Gradient Checkpointing for BPTT
- **Chosen:** Gradient checkpointing every 16 steps during truncated BPTT (seq_len=128).
- **Why:** Without checkpointing, transformer activations across 128 steps use ~6.4 GB. With checkpointing every 16 steps: ~400 MB. Recomputation overhead is ~20% extra forward pass time — small vs the overall speedup.

### D12: Order Book Grid — Offset-Pointer with Padded Grid (400 levels)
- **Chosen:** 400 levels per side (200 usable + 100 padding each end). Per-env offset pointer `(2048, 5)` int32 instead of physical data movement. Re-centering = adjust offset. Physical re-center only when offset hits padding boundary (~once per episode).
- **Rejected:** `torch.roll` based re-centering. Cannot handle per-env shifts (each env has different mid-price). Also requires separate opposite-direction logic for bids vs asks, and wrap-around zeroing. Error-prone.
- **Why:** Zero data movement, simpler code, correct for per-env price drift. The extra 200 levels of padding (200 MB) is the cost of correctness, not a tradeoff.

### D13: Pro-Rata Fill Deduction for agent_resting
- **Chosen:** When consuming `fill_qty` from a level, deduct proportionally from all agents resting at that level: `agent_resting *= (1 - fill_qty / level_qty)`.
- **Why:** Without this, `agent_resting` becomes stale after other agents' fills, breaking the cancel-and-replace invariant. Pro-rata is one extra multiply per consumed level. Maintains `sum(agent_resting) <= levels` at all times.

### D14: Independent Regime Per Env (corrected from D10)
- **Chosen:** Each of 2048 envs has independent regime Markov transitions and Cholesky factors. Batched `torch.linalg.cholesky` on (2048, 5, 5) — single GPU kernel ~0.1ms.
- **Why:** Independent regime paths give genuinely diverse training data. Cost is negligible for 5×5 matrices.

### D15: CRITICAL RULE — Exact Logic Replication
- **Rule:** The GPU vectorized code must replicate the EXACT same logic, formulas, and behavior as the CPU code. Improvements and better approaches are welcome, but simplifications that remove existing correctness are forbidden.
- **Both paths required:** RL path (network forward pass) AND rule-based fallback (A-S, EMA crossover, Z-score, TWAP + vol-adaptive) must be vectorized on GPU — needed for ablation studies comparing RL vs rule-based zoo agents.

### D16: GPU Memory Budget
- Total estimated: ~17 GB on L40S (46 GB). 63% headroom.
- Order book + agent_resting: 432 MB
- PPO rollout buffer (2048 × 2500 × 775): 16 GB (dominant)
- Student network + BPTT checkpointing: 450 MB
- Zoo networks: 33 MB
- No memory compromise anywhere — every choice was made for correctness/performance, not to save memory.
