#!/bin/bash
# Create the Python environment for the pipeline: a virtual environment with the versions in requirements.txt.
# Usage:  bash scripts/setup_env.sh [ENV_DIR]        (default: $HOME/envs/mmos)
# On Alliance clusters load a Python module first (module load StdEnv/2023 python/3.11) and run this on a login
# node; add --no-index to the pip lines to use the cluster's wheelhouse, relaxing a pin if a version is missing.
set -euo pipefail
ENV_DIR=${1:-$HOME/envs/mmos}
python -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
pip install -r "$(dirname "$0")/../requirements.txt"
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| CUDA available:', torch.cuda.is_available())"
echo "Environment ready in $ENV_DIR"
