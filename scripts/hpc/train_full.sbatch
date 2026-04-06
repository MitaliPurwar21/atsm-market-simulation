#!/bin/bash
#SBATCH --job-name=atsm_train
#SBATCH --account=torch_pr_932_general
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --cpus-per-task=4

# ATSM: Full-scale teacher-student training on NYU Greene
# Usage: sbatch scripts/hpc/train_full.sbatch

module purge
module load anaconda3/2025.06

mkdir -p logs

cd /scratch/ig2671/student-teacher

export CONDA_ENVS_PATH=/scratch/ig2671/conda_envs
export CONDA_PKGS_DIRS=/scratch/ig2671/conda_pkgs
export PIP_CACHE_DIR=/scratch/ig2671/pip_cache
export TMPDIR=/scratch/ig2671/tmp
mkdir -p $TMPDIR

eval "$(conda shell.bash hook)"
conda activate /scratch/ig2671/conda_envs/atsm

echo "=================================================="
echo "ATSM Full-Scale Training"
echo "Job ID: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Config: configs/hpc_full.yaml"
echo "Time: $(date)"
echo "=================================================="

# Check for existing checkpoint to resume from
CKPT_DIR="checkpoints/atsm-hpc-full"
if [ -f "${CKPT_DIR}/final.pt" ]; then
    echo "Final checkpoint exists — skipping training"
    exit 0
fi

# --- Step 1: Train zoo agents to RL v2 (~30 min) ---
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

# --- Step 2: Train student + teacher (~4-5 days) ---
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
