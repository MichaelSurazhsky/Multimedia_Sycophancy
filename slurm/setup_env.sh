#!/bin/bash
# One-time setup on the cluster LOGIN node (has internet): Python env + Gemma 4 weights.
# Run from the project root (the folder that holds Multimedia_Sycophancy/, items/, media/ ...):
#
#   bash Multimedia_Sycophancy/slurm/setup_env.sh
#
# Before running: accept the Gemma license on https://huggingface.co/google/gemma-4-12B-it with your
# Hugging Face account, and make a read token (https://huggingface.co/settings/tokens).
# Optional: export HF_TOKEN=hf_... first, to skip the interactive login.
set -euo pipefail
cd "$(dirname "$0")/../.."                        # project root

# Model weights are ~25 GB: keep the cache on the group storage, not in $HOME.
export HF_HOME="${HF_HOME:-/groups/orentsur_group/$USER/hf_cache}"
mkdir -p "$HF_HOME"

# The system python is 3.9; current transformers needs >= 3.10. Get 3.11 from conda, then make a
# plain venv from it (so jobs only need `source .venv-gemma/bin/activate`).
CONDA_PY_ENV="/groups/orentsur_group/$USER/conda/py311"
if [ ! -x "$CONDA_PY_ENV/bin/python" ]; then
    module load anaconda
    conda create -y -p "$CONDA_PY_ENV" python=3.11
fi
# rebuild the venv if it was made with another python (e.g. the system 3.9)
if [ -d .venv-gemma ] && ! .venv-gemma/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' 2>/dev/null; then
    echo "removing .venv-gemma (not Python 3.11)"; rm -rf .venv-gemma
fi
[ -d .venv-gemma ] || "$CONDA_PY_ENV/bin/python" -m venv .venv-gemma
source .venv-gemma/bin/activate
pip install -U pip
# CUDA 12.8 wheels: needed for the RTX PRO 6000 (Blackwell) nodes, fine on L40S too
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -U transformers accelerate librosa pyyaml pydantic huggingface_hub

# log in once (token stored under $HF_HOME), then download the weights so GPU jobs can run offline
if [ -f "$HF_HOME/token" ]; then
    echo "already logged in to Hugging Face"
elif [ -n "${HF_TOKEN:-}" ]; then
    hf auth login --token "$HF_TOKEN"
else
    hf auth login
fi
hf download google/gemma-4-12B-it

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__)
from transformers import AutoModelForMultimodalLM  # fails here if transformers is too old for Gemma 4
print("AutoModelForMultimodalLM OK")
EOF
echo "Setup done. HF_HOME=$HF_HOME"
