#!/bin/bash
#SBATCH --job-name=atsm-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/train-%A-%a.log
# One array task per teacher condition and seed:
#   0-2: ppo, none, random with seed 42      3-5: seed 123      6-8: seed 456
#   9-11: seed 789                           12-14: seed 1024
# Runs that hit the time limit continue when the same command is submitted
# again; finished runs exit immediately.
#
# Usage:
#   sbatch --account=<allocation> scripts/zaratan/train.sbatch
#   sbatch --account=<allocation> --array=0-14%3 scripts/zaratan/train.sbatch
set -euo pipefail

TEACHERS=(ppo none random)
SEEDS=(42 123 456 789 1024)
TEACHER=${TEACHERS[$((SLURM_ARRAY_TASK_ID % 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 3))]}

module purge
module load "${PYTHON_MODULE:-python}"
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export ATSM_SAVE_EVERY_N="${ATSM_SAVE_EVERY_N:-10}"

echo "teacher=$TEACHER seed=$SEED node=$(hostname) start=$(date)"
python scripts/train.py \
    --config configs/zaratan.yaml \
    --teacher "$TEACHER" \
    --seed "$SEED" \
    --iterations "${ITERATIONS:-1000}" \
    --device cuda \
    --gpu-env --gpu-batch-size "${GPU_BATCH_SIZE:-256}" \
    --resume auto
