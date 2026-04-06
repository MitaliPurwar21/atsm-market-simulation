#!/bin/bash
#SBATCH --job-name=atsm_eval
#SBATCH --account=torch_pr_932_general
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --cpus-per-task=4

# ATSM: Full evaluation + statistical tests + figure generation
# Run AFTER training completes.
# Usage: sbatch scripts/hpc/evaluate.sbatch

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

set -e  # exit on any failure

echo "=================================================="
echo "ATSM Evaluation Pipeline"
echo "Job ID: $SLURM_JOB_ID"
echo "Time: $(date)"
echo "=================================================="

# Step 1: Evaluate all baselines
python scripts/evaluate.py \
    --config configs/hpc_full.yaml \
    --output results \
    --num-steps 2000 \
    --log-level INFO

# Step 2: Generate figures
python scripts/visualize.py \
    --results results/atsm-hpc-full \
    --format pdf \
    --log-level INFO

echo "Evaluation completed successfully at: $(date)"
