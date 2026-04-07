#!/bin/bash
# ATSM: One-time environment setup on NYU Torch HPC
# Everything installs to /scratch — nothing in $HOME
# GPU: L40S (46GB) on l40s_public partition
# Usage: bash scripts/hpc/setup_env.sh

set -e

SCRATCH=/scratch/ig2671
PROJECT_DIR=$SCRATCH/student-teacher
CONDA_ENV_DIR=$SCRATCH/conda_envs/atsm

echo "=== ATSM Environment Setup ==="
echo "All files go to: $SCRATCH"
echo ""

module purge
module load anaconda3/2025.06

# Force ALL conda/pip paths to scratch (never $HOME)
export CONDA_ENVS_PATH=$SCRATCH/conda_envs
export CONDA_PKGS_DIRS=$SCRATCH/conda_pkgs
export PIP_CACHE_DIR=$SCRATCH/pip_cache
export TMPDIR=$SCRATCH/tmp
export XDG_CACHE_HOME=$SCRATCH/.cache
export HOME_BACKUP=$HOME
mkdir -p $CONDA_ENVS_PATH $CONDA_PKGS_DIRS $PIP_CACHE_DIR $TMPDIR $XDG_CACHE_HOME

eval "$(conda shell.bash hook)"

# Create conda environment on scratch
if [ -d "$CONDA_ENV_DIR" ]; then
    echo "Conda env already exists at $CONDA_ENV_DIR — skipping creation"
else
    echo "Creating conda environment at $CONDA_ENV_DIR..."
    conda create -y -p $CONDA_ENV_DIR python=3.12
fi

conda activate $CONDA_ENV_DIR

# Verify python is on scratch
PYTHON_PATH=$(which python)
echo "Python path: $PYTHON_PATH"
if [[ "$PYTHON_PATH" != *scratch* ]]; then
    echo "WARNING: Python is NOT on scratch! Path: $PYTHON_PATH"
    exit 1
fi

# Install PyTorch with CUDA 12.4 (driver 580.82 / CUDA 13.0 supports this)
echo "Installing PyTorch with CUDA 12.4..."
pip install --cache-dir $PIP_CACHE_DIR \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies (to scratch conda env's site-packages)
echo "Installing ATSM and dependencies..."
cd $PROJECT_DIR
pip install --cache-dir $PIP_CACHE_DIR -e ".[dev]"

# Verify everything
echo ""
echo "=== Verification ==="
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
try:
    import pymc
    print(f'PyMC: {pymc.__version__}')
except ImportError:
    print('PyMC: not installed (optional — needed for Bayesian eval only)')
import gymnasium
print(f'Gymnasium: {gymnasium.__version__}')
"

# Verify nothing leaked to $HOME
echo ""
echo "=== Checking \$HOME is clean ==="
if [ -d "$HOME_BACKUP/.conda/pkgs" ]; then
    HOME_SIZE=$(du -sh "$HOME_BACKUP/.conda/pkgs" 2>/dev/null | cut -f1)
    echo "WARNING: \$HOME/.conda/pkgs exists ($HOME_SIZE) — may have pre-existing packages"
else
    echo "OK: No conda packages in \$HOME"
fi

echo ""
echo "=== Setup complete ==="
echo "All installed to: $SCRATCH"
echo ""
echo "Next steps:"
echo "  1. srun --account=torch_pr_932_general --partition=l40s_public --gres=gpu:l40s:1 --mem=32GB --time=00:15:00 --pty bash"
echo "  2. cd $PROJECT_DIR && bash scripts/hpc/sanity_test.sh cuda"
echo "  3. sbatch scripts/hpc/train_full.sbatch"
