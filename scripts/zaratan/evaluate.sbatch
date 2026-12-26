#!/bin/bash
#SBATCH --job-name=atsm-eval
#SBATCH --partition=standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/eval-%j.log
# Evaluates all finished runs in checkpoints/ on CPU cores; no GPU needed.
#
# Usage: sbatch --account=<allocation> scripts/zaratan/evaluate.sbatch
set -euo pipefail

module purge
module load "${PYTHON_MODULE:-python}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

python scripts/evaluate.py \
    --config configs/zaratan.yaml \
    --checkpoints checkpoints \
    --output results/zaratan \
    --workers "$SLURM_CPUS_PER_TASK"
python scripts/visualize.py --results results/zaratan --runs checkpoints
