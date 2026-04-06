#!/bin/bash
# ATSM: One-time environment setup on NYU Greene HPC
# Usage: bash scripts/hpc/setup_env.sh

set -e

echo "Setting up ATSM environment on NYU Greene..."

module purge
module load anaconda3/2025.06

export CONDA_ENVS_PATH=/scratch/ig2671/conda_envs
export CONDA_PKGS_DIRS=/scratch/ig2671/conda_pkgs
export PIP_CACHE_DIR=/scratch/ig2671/pip_cache
export TMPDIR=/scratch/ig2671/tmp
mkdir -p $CONDA_ENVS_PATH $CONDA_PKGS_DIRS $PIP_CACHE_DIR $TMPDIR

eval "$(conda shell.bash hook)"

# Create conda environment
echo "Creating conda environment..."
conda create -y -p /scratch/ig2671/conda_envs/atsm python=3.12

conda activate /scratch/ig2671/conda_envs/atsm

# Install PyTorch with CUDA
echo "Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
echo "Installing ATSM dependencies..."
cd /scratch/ig2671/student-teacher
pip install -e ".[dev]"

# Verify installation
echo "Verifying installation..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
import atsm
print('ATSM package: OK')
import polars
print(f'Polars: {polars.__version__}')
import pymc
print(f'PyMC: {pymc.__version__}')
"

echo "Setup complete. Clone your repo to /scratch/ig2671/student-teacher first."
echo ""
echo "Workflow:"
echo "  1. sbatch scripts/hpc/train_full.sbatch        # main training (~3-5 days)"
echo "  2. sbatch scripts/hpc/train_ablations.sbatch    # ablations in parallel (~3-5 days)"
echo "  3. sbatch scripts/hpc/evaluate.sbatch           # eval + figures (~4 hours)"
