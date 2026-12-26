#!/bin/bash
# Create the Python environment on Zaratan. Run once, on a login node, from
# the repository in your scratch directory.
#
# Usage: bash scripts/zaratan/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

module purge
module load "${PYTHON_MODULE:-python}"
python3 -c 'import sys; assert sys.version_info >= (3, 11), sys.version' || {
    echo "Python 3.11 or newer is required. Run 'module avail python' and set PYTHON_MODULE."
    exit 1
}

# The home directory quota is 10 GB, so keep the pip cache next to the code.
export PIP_CACHE_DIR="$PWD/.pip_cache"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
rm -rf "$PIP_CACHE_DIR"

mkdir -p logs
python -c 'import atsm, torch; print("torch", torch.__version__, "CUDA build", torch.version.cuda)'
echo "Environment ready. Next: sbatch --account=<allocation> scripts/zaratan/smoke.sbatch"
