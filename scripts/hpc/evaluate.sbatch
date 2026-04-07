#!/bin/bash
#SBATCH --job-name=atsm_eval
#SBATCH --account=torch_pr_932_general
#SBATCH --partition=l40s_public
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=46GB
#SBATCH --cpus-per-task=8

# ATSM: Full evaluation + statistical tests + figure generation
# Run AFTER training + ablations complete.
# Usage: sbatch scripts/hpc/evaluate.sbatch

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

set -e

echo "=================================================="
echo "ATSM Evaluation Pipeline"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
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
