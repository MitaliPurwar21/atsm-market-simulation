#!/bin/bash
#SBATCH --job-name=atsm_ablation
#SBATCH --account=torch_pr_932_general
#SBATCH --partition=l40s_public
#SBATCH --output=logs/ablation_%A_%a.out
#SBATCH --error=logs/ablation_%A_%a.err
#SBATCH --time=7-00:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=46GB
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1%2

# ATSM: Ablation study training on NYU Torch HPC
# Runs no-teacher and random-teacher ablations as SLURM array job.
# Usage: sbatch scripts/hpc/train_ablations.sbatch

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

# Ablation configs
CONFIGS=("configs/ablation_no_teacher.yaml" "configs/ablation_random_teacher.yaml")
NAMES=("no-teacher" "random-teacher")

CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}

echo "=================================================="
echo "ATSM Ablation Training: $NAME"
echo "Job ID: $SLURM_JOB_ID, Array Task: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Config: $CONFIG"
echo "Time: $(date)"
echo "=================================================="

# Use same zoo checkpoints as main training
ZOO_DIR="zoo_checkpoints/atsm-hpc-full"

python scripts/train.py \
    --config $CONFIG \
    --device cuda \
    --checkpoint-dir checkpoints \
    --zoo-checkpoints "$ZOO_DIR" \
    --log-level INFO

if [ $? -eq 0 ]; then
    echo "Ablation $NAME completed successfully at: $(date)"
else
    echo "Ablation $NAME failed at: $(date)"
    exit 1
fi
