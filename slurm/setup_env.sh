#!/bin/bash
# One-time setup on the cluster LOGIN node (has internet): Python env + Gemma 4 weights.
#
#   bash Multimedia_Sycophancy/slurm/setup_env.sh
#
# Before running: accept the Gemma license on https://huggingface.co/google/gemma-4-12B-it with your
# Hugging Face account, and make a read token (https://huggingface.co/settings/tokens).
set -euo pipefail
cd "$(dirname "$0")/../.."                        # project root

# Model weights are ~25 GB: keep the cache on the group storage, not in $HOME.
export HF_HOME="${HF_HOME:-/groups/orentsur_group/$USER/hf_cache}"
mkdir -p "$HF_HOME"

# module load python/3.11   # if your cluster uses environment modules
python3 -m venv .venv-gemma
source .venv-gemma/bin/activate
pip install -U pip
pip install -U torch torchvision transformers accelerate librosa pyyaml pydantic huggingface_hub

# log in once (stores the token under $HF_HOME), then download the weights so the GPU job runs offline
hf auth login || huggingface-cli login
hf download google/gemma-4-12B-it || huggingface-cli download google/gemma-4-12B-it

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
from transformers import AutoModelForMultimodalLM  # fails here if transformers is too old for Gemma 4
print("AutoModelForMultimodalLM OK")
EOF
echo "Setup done. Add to your job scripts:  export HF_HOME=$HF_HOME"
