#!/bin/bash
# HPC Sanity Test — verifies the FULL pipeline before long training jobs.
#
# Tests everything:
#   1. Unit tests pass
#   2. Zoo v2 RL training → save checkpoints
#   3. Imitation pre-training (behavioral cloning)
#   4. PPO teacher + LSTM student (truncated BPTT) with RL zoo agents
#   5. Checkpoint save/load
#
# Usage (on HPC, inside an interactive srun session):
#   srun --account=torch_pr_932_general --partition=l40s_public --gres=gpu:l40s:1 --mem=32GB --time=00:15:00 --pty bash
#   cd /scratch/ig2671/student-teacher
#   module load anaconda3/2025.06 && eval "$(conda shell.bash hook)" && conda activate /scratch/ig2671/conda_envs/atsm
#   bash scripts/hpc/sanity_test.sh cuda
#
# Usage (local, CPU):
#   bash scripts/hpc/sanity_test.sh

set -euo pipefail

DEVICE="${1:-cpu}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

SANITY_DIR="/tmp/atsm-sanity-test"
rm -rf "$SANITY_DIR"

echo "=== ATSM HPC Sanity Test ==="
echo "Project dir: $PROJECT_DIR"
echo "Device: $DEVICE"
echo "Python: $(python --version)"
if [ "$DEVICE" = "cuda" ]; then
    echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
fi
echo ""

# Step 1: Unit tests
echo "--- Step 1: Unit tests ---"
python -m pytest tests/unit/ -x --tb=short -q
echo ""

# Step 2: Train zoo agents to RL v2
echo "--- Step 2: Zoo v2 RL training ---"
python scripts/train_zoo.py \
    --config configs/sanity.yaml \
    --output-dir "$SANITY_DIR/zoo_checkpoints" \
    --device "$DEVICE" \
    --log-level INFO
echo ""

# Verify zoo checkpoints
ZOO_DIR="$SANITY_DIR/zoo_checkpoints/atsm-sanity"
if [ -d "$ZOO_DIR" ]; then
    echo "Zoo checkpoints saved:"
    ls -lh "$ZOO_DIR/"
else
    echo "ERROR: Zoo checkpoints not found at $ZOO_DIR"
    exit 1
fi
echo ""

# Step 3: Full training (imitation + PPO teacher + LSTM student + RL zoo agents)
echo "--- Step 3: Full pipeline training ---"
echo "  - Imitation pre-training (BC)"
echo "  - PPO teacher with LSTM student (truncated BPTT, seq_len=16)"
echo "  - RL zoo agents (v2) from checkpoints"
# Use --gpu-env on CUDA to test the VectorizedMarketEnv path
GPU_ENV_FLAG=""
if [ "$DEVICE" = "cuda" ]; then
    GPU_ENV_FLAG="--gpu-env --gpu-batch-size 64"
    echo "  - GPU-vectorized market env (64 parallel envs for sanity)"
fi
python scripts/train.py \
    --config configs/sanity.yaml \
    --device "$DEVICE" \
    --checkpoint-dir "$SANITY_DIR/checkpoints" \
    --zoo-checkpoints "$ZOO_DIR" \
    --log-level INFO \
    $GPU_ENV_FLAG
echo ""

# Step 4: Verify final checkpoint
CKPT="$SANITY_DIR/checkpoints/atsm-sanity/final.pt"
if [ -f "$CKPT" ]; then
    echo "--- Step 4: Final checkpoint saved ---"
    ls -lh "$CKPT"
else
    echo "ERROR: Final checkpoint not found at $CKPT"
    exit 1
fi

echo ""
echo "=== All sanity checks passed ==="
echo ""
echo "Ready for HPC. Submit jobs:"
echo "  sbatch scripts/hpc/train_full.sbatch"
echo "  sbatch scripts/hpc/train_ablations.sbatch  (after main training)"
echo "  sbatch scripts/hpc/evaluate.sbatch          (after ablations)"
