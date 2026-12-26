#!/bin/bash
#SBATCH --job-name=atsm-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/smoke-%j.log
# Five full-size iterations: checks the installation and reports time per
# iteration and peak GPU memory, which are needed to plan the real runs.
#
# Usage: sbatch --account=<allocation> scripts/zaratan/smoke.sbatch
set -euo pipefail

module purge
module load "${PYTHON_MODULE:-python}"
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export ATSM_SAVE_EVERY_N=1

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
    --format=csv -l 10 > "logs/smoke-gpu-$SLURM_JOB_ID.csv" &
trap 'kill %1' EXIT

python scripts/train.py \
    --config configs/zaratan.yaml \
    --teacher random \
    --iterations 5 \
    --device cuda \
    --gpu-env --gpu-batch-size "${GPU_BATCH_SIZE:-256}" \
    --checkpoint-dir "checkpoints/smoke-$SLURM_JOB_ID"
