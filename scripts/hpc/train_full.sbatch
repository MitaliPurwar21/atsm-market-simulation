#!/bin/bash
#SBATCH --job-name=atsm_train
#SBATCH --account=torch_pr_932_general
#SBATCH --partition=l40s_public
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --time=01:50:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=46GB
#SBATCH --cpus-per-task=8
# Short walltime + dependency chain. NYU kills jobs whose mean GPU util
# falls below 50% over a 2h window. Each segment runs ≤1h50m, flushes a
# full-state checkpoint, and submits the next link via --dependency.
# Training resumes bit-exact across segments (Adam moments, all RNG
# streams, teacher reward normalizer, mutated entropy_coeff).

# ATSM: Full-scale training on NYU Torch HPC — SINGLE GPU JOB
# GPU utilization >50% throughout:
#   Step 1: Zoo RL training (VectorizedZooSimulator) — ~80% GPU, ~15 min
#   Step 2: Imitation BC — ~60-70% GPU, ~30 min
#   Step 3: Outer loop (VectorizedMarketEnv, 2048 parallel envs) — >50% GPU, ~hours
# All RL-based zoo agents loaded from checkpoints for the outer loop.
# Usage: sbatch scripts/hpc/train_full.sbatch

module purge
module load anaconda3/2025.06

mkdir -p logs

cd /scratch/at7095/student-teacher

export CONDA_ENVS_PATH=/scratch/at7095/conda_envs
export CONDA_PKGS_DIRS=/scratch/at7095/conda_pkgs
export PIP_CACHE_DIR=/scratch/at7095/pip_cache
export XDG_CACHE_HOME=/scratch/at7095/.cache
export TMPDIR=/scratch/at7095/tmp
mkdir -p $TMPDIR $XDG_CACHE_HOME

# Reduce CUDA allocator fragmentation. Prior run (job 5973800) died with
# ~1.4 GiB "reserved but unallocated" while trying to allocate 938 MiB —
# classic fragmentation. expandable_segments lets the allocator grow
# segments instead of failing on near-full memory.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Wall-clock budget handed to the training loop. 4800s = 80m. Job
# 6738341 proved 6000s was too generous: BC pretraining consumes ~28m
# BEFORE train_outer_loop runs, so wall_start begins ~30m into the
# SLURM slot. With 100m budget SLURM walltime (110m) kills 20m before
# our wall-check would fire — no clean exit, no checkpoint, no chain
# resubmit. 4800s leaves:
#   28m BC + 80m outer + 2m save = 110m total, matches SLURM --time.
# On link 2+ BC skips (see scripts/train.py guard), so full 80m+ is
# actually spent in outer loop. Tune down further if BC stays this long.
export ATSM_WALL_LIMIT_SEC="${ATSM_WALL_LIMIT_SEC:-4800}"
# Periodic checkpoint cadence in outer iterations. 10 chosen empirically
# from job 6738341: reached iter 30 in 80 minutes, so iter 10 lands
# within ~25 minutes. Previous default (50) never triggered before the
# SLURM kill, leaving the chain with nothing to resume from.
export ATSM_SAVE_EVERY_N="${ATSM_SAVE_EVERY_N:-10}"
# Defensive chain-depth cap. Stops runaway resubmission if something
# goes wrong and final.pt never lands.
export ATSM_CHAIN_DEPTH="${ATSM_CHAIN_DEPTH:-0}"
export ATSM_CHAIN_MAX="${ATSM_CHAIN_MAX:-200}"

eval "$(conda shell.bash hook)"
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh && conda activate base

# W&B experiment tracking (optional — training continues without it)
[ -f /scratch/at7095/.wandb_env ] && source /scratch/at7095/.wandb_env

echo "=================================================="
echo "ATSM Full-Scale Training (Single GPU Job)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Config: configs/hpc_full.yaml"
echo "Time: $(date)"
echo "=================================================="

# Background GPU utilization watchdog. Samples utilization.gpu and
# memory.used every 30s and appends to logs/util_${SLURM_JOB_ID}.log. Used
# as post-hoc evidence for NYU's <50% utilization policy and as a live
# debugging aid — if the tail of util_${SLURM_JOB_ID}.log shows prolonged
# <50% values the training loop is idle and the run should be killed.
UTIL_LOG="logs/util_${SLURM_JOB_ID}.log"
echo "timestamp,gpu_util_pct,mem_used_mib,mem_total_mib" > "$UTIL_LOG"
(
    while true; do
        STATS=$(nvidia-smi \
            --query-gpu=utilization.gpu,memory.used,memory.total \
            --format=csv,noheader,nounits 2>/dev/null \
            | head -1 | tr -d ' ')
        if [ -n "$STATS" ]; then
            echo "$(date +%s),${STATS}" >> "$UTIL_LOG"
        fi
        sleep 30
    done
) &
WATCHDOG_PID=$!
trap "kill $WATCHDOG_PID 2>/dev/null" EXIT

# Check for existing checkpoint to resume from
CKPT_DIR="checkpoints/atsm-hpc-full"
if [ -f "${CKPT_DIR}/final.pt" ]; then
    echo "Final checkpoint exists — skipping training"
    exit 0
fi

# --- Step 1: Zoo agents — D17 RULE-BASED (no RL training) ---
# configs/hpc_full.yaml sets rl_enabled=false for all 4 RL-eligible types
# (market_maker, momentum, mean_reversion, manipulator). Rule-based paths:
# Avellaneda-Stoikov MM / OU mean-reversion / EMA momentum / state-machine
# manipulator. Noise (random) + institutional (TWAP) already rule-based.
# Result: 0 RL + 15 rule-based = 15 agents. Zero checkpoints needed.
# ZOO_DIR still passed to train.py; load_zoo_checkpoints returns {} → rule
# path in VectorizedMarketEnv.trained_zoo_networks check.
# To re-enable RL zoo: flip rl_enabled=true in config, uncomment block below,
# and fix --output-dir path (was zoo_checkpoints, should be $ZOO_DIR).
ZOO_DIR="zoo_checkpoints/atsm-hpc-full"
echo "Skipping zoo RL training — D17 rule-based zoo (rl_enabled=false)"
# if [ -d "$ZOO_DIR" ] && [ "$(ls -A $ZOO_DIR/*.pt 2>/dev/null)" ]; then
#     echo "Zoo checkpoints found — skipping zoo training"
# else
#     echo "Training zoo agents to RL v2..."
#     python scripts/train_zoo.py \
#         --config configs/hpc_full.yaml \
#         --output-dir "$ZOO_DIR" \
#         --device cuda \
#         --log-level INFO
#     echo "Zoo training complete at: $(date)"
# fi

# --- Step 2+3: BC pre-training + Outer loop with GPU market env ---
# --gpu-env enables VectorizedMarketEnv (1024 parallel envs on GPU)
# Zoo agents are RULE-BASED per D17 — vectorized Avellaneda-Stoikov /
# OU / momentum / state-machine paths. No per-agent PPO forward passes
# during rollout, so rollout is 1-2 big GPU kernels per step instead of
# 15 tiny ones, which keeps GPU utilisation above NYU's 50% policy
# threshold (job 6165887 was killed at iter 10 for low util when zoo
# agents were RL and rollout was dominated by per-agent micro-kernels).
#
# GPU-batch-size 512. Earlier bump to 1024 OOM'd in transformer FFN
# dropout at PPO update time (job 6408677, 2026-04-16): flattened rollout
# (2500*1024, 769) + bf16 activations across 4 transformer layers +
# dropout mask clones exceeded the 44.4 GB L40S allocatable VRAM. 512
# halves both rollout buffer and per-minibatch activation footprint.
RESUME_ARG=""
LATEST_CKPT=$(ls -t ${CKPT_DIR}/checkpoint_*.pt 2>/dev/null | head -1)
if [ -n "$LATEST_CKPT" ]; then
    RESUME_ARG="--resume $LATEST_CKPT"
    echo "Resuming from checkpoint: $LATEST_CKPT"
else
    echo "Starting fresh training (no checkpoints found)"
fi

PYTHONUNBUFFERED=1 python scripts/train.py \
    --config configs/hpc_full.yaml \
    --device cuda \
    --checkpoint-dir checkpoints \
    --zoo-checkpoints "$ZOO_DIR" \
    --gpu-env \
    --gpu-batch-size 512 \
    --log-level INFO \
    $RESUME_ARG

TRAIN_STATUS=$?
echo "Training segment exit status: $TRAIN_STATUS at $(date)"

# Chain-resubmit decision. Three terminal states:
#   (1) final.pt present → training fully complete, stop
#   (2) TRAINING_INCOMPLETE sentinel present AND exit 0 → clean wall-exit,
#       checkpoint flushed, resubmit next link
#   (3) non-zero exit → hard crash, do NOT blindly resubmit; let operator
#       inspect logs
SENTINEL="${CKPT_DIR}/TRAINING_INCOMPLETE"
FINAL="${CKPT_DIR}/final.pt"

if [ -f "$FINAL" ]; then
    echo "final.pt present — training complete, chain terminates."
    exit 0
fi

if [ "$TRAIN_STATUS" -ne 0 ]; then
    echo "Segment crashed (exit $TRAIN_STATUS). Not resubmitting — inspect logs."
    exit "$TRAIN_STATUS"
fi

if [ ! -f "$SENTINEL" ]; then
    echo "No sentinel and no final.pt — unexpected clean exit. Not resubmitting."
    exit 1
fi

NEXT_DEPTH=$((ATSM_CHAIN_DEPTH + 1))
if [ "$NEXT_DEPTH" -gt "$ATSM_CHAIN_MAX" ]; then
    echo "Chain depth $NEXT_DEPTH exceeds ATSM_CHAIN_MAX=$ATSM_CHAIN_MAX — stopping."
    exit 1
fi

echo "Resubmitting chain link $NEXT_DEPTH via --dependency=afterany:$SLURM_JOB_ID"
sbatch \
    --dependency=afterany:"$SLURM_JOB_ID" \
    --export=ALL,ATSM_CHAIN_DEPTH="$NEXT_DEPTH",ATSM_CHAIN_MAX="$ATSM_CHAIN_MAX",ATSM_WALL_LIMIT_SEC="$ATSM_WALL_LIMIT_SEC",ATSM_SAVE_EVERY_N="$ATSM_SAVE_EVERY_N" \
    "$0"
