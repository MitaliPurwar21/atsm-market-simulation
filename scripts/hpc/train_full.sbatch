#!/bin/bash
#SBATCH --job-name=atsm_train
#SBATCH --account=torch_pr_932_general
#SBATCH --partition=l40s_public
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --time=7-00:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=46GB
#SBATCH --cpus-per-task=8

# ATSM: Full-scale teacher-student training on NYU Torch HPC
# GPU: NVIDIA L40S (46GB VRAM) — 68 nodes, fast scheduling
# Fallback: change partition to h200_public and gres to gpu:h200:1 for faster GPU (longer queue)
# Usage: sbatch scripts/hpc/train_full.sbatch

module purge
module load anaconda3/2025.06

mkdir -p logs

cd /scratch/ig2671/student-teacher

export CONDA_ENVS_PATH=/scratch/ig2671/conda_envs
export CONDA_PKGS_DIRS=/scratch/ig2671/conda_pkgs
export PIP_CACHE_DIR=/scratch/ig2671/pip_cache
export XDG_CACHE_HOME=/scratch/ig2671/.cache
export TMPDIR=/scratch/ig2671/tmp
mkdir -p $TMPDIR $XDG_CACHE_HOME

eval "$(conda shell.bash hook)"
conda activate /scratch/ig2671/conda_envs/atsm

# W&B experiment tracking (optional — training continues without it)
[ -f /scratch/ig2671/.wandb_env ] && source /scratch/ig2671/.wandb_env

echo "=================================================="
echo "ATSM Full-Scale Training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Config: configs/hpc_full.yaml"
echo "Time: $(date)"
echo "=================================================="

# Check for existing checkpoint to resume from
CKPT_DIR="checkpoints/atsm-hpc-full"
if [ -f "${CKPT_DIR}/final.pt" ]; then
    echo "Final checkpoint exists — skipping training"
    exit 0
fi

# --- Step 1: Train zoo agents to RL v2 (~30 min on L40S) ---
# 4 types get RL: market_maker, momentum, mean_reversion, manipulator
# 2 types stay rule-based: noise (random by design), institutional (TWAP)
# Result: 9 RL + 6 rule-based = 15 agents
ZOO_DIR="zoo_checkpoints/atsm-hpc-full"
if [ -d "$ZOO_DIR" ] && [ "$(ls -A $ZOO_DIR/*.pt 2>/dev/null)" ]; then
    echo "Zoo checkpoints found — skipping zoo training"
else
    echo "Training zoo agents to RL v2..."
    python scripts/train_zoo.py \
        --config configs/hpc_full.yaml \
        --output-dir zoo_checkpoints \
        --device cuda \
        --log-level INFO
    echo "Zoo training complete at: $(date)"
fi

# --- Step 2: Train student + teacher ---
# Imitation pre-training (500 epochs BC) → PPO teacher + LSTM student (truncated BPTT)
# With RL zoo agents (9 RL + 6 rule-based)
RESUME_ARG=""
LATEST_CKPT=$(ls -t ${CKPT_DIR}/checkpoint_*.pt 2>/dev/null | head -1)
if [ -n "$LATEST_CKPT" ]; then
    RESUME_ARG="--resume $LATEST_CKPT"
    echo "Resuming from checkpoint: $LATEST_CKPT"
else
    echo "Starting fresh training (no checkpoints found)"
fi

python scripts/train.py \
    --config configs/hpc_full.yaml \
    --device cuda \
    --checkpoint-dir checkpoints \
    --zoo-checkpoints "$ZOO_DIR" \
    --log-level INFO \
    $RESUME_ARG

if [ $? -eq 0 ]; then
    echo "Training completed successfully at: $(date)"
else
    echo "Training failed at: $(date)"
    exit 1
fi
