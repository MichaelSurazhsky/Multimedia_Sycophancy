#!/bin/bash
# Run the sycophancy experiment on Gemma 4 12B, one GPU.
#
#   sbatch Multimedia_Sycophancy/slurm/gemma_run.sbatch                          # smoke test only (default)
#   sbatch --export=ALL,STEP=avqa   Multimedia_Sycophancy/slurm/gemma_run.sbatch
#   sbatch --export=ALL,STEP=tiktok Multimedia_Sycophancy/slurm/gemma_run.sbatch
#   sbatch --export=ALL,STEP=all    Multimedia_Sycophancy/slurm/gemma_run.sbatch  # avqa, then tiktok
#
# Resubmitting resumes: trials already in results/gemma_*_runs.jsonl are skipped.
# To stop gracefully: touch results/STOP   (or scancel; the current trial is then simply redone).
#
# The model needs ~25 GB of GPU memory in bf16, plus video frames: ask for a 40 GB+ GPU
# (A100 / L40S / A6000). Set the partition / account / GPU lines for your cluster.

#SBATCH --job-name=gemma-syco
#SBATCH --gpus=1
##SBATCH --gres=gpu:1                 # older clusters use this form instead of --gpus
##SBATCH --constraint=a100            # or e.g. "l40s|a100|rtx_6000"
##SBATCH --partition=main             # set to your cluster's GPU partition
##SBATCH --account=orentsur_group     # if your cluster requires one
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=Multimedia_Sycophancy/slurm/logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p Multimedia_Sycophancy/slurm/logs

export HF_HOME="${HF_HOME:-/groups/orentsur_group/$USER/hf_cache}"
export HF_HUB_OFFLINE=1          # weights were downloaded by setup_env.sh; compute nodes may have no internet
export TOKENIZERS_PARALLELISM=false
source .venv-gemma/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv

STEP="${STEP:-smoke}"
RUN="python -u Multimedia_Sycophancy/runner.py --backend gemma"

case "$STEP" in
  smoke)  python -u Multimedia_Sycophancy/slurm/gemma_smoke.py ;;
  avqa)   $RUN --dataset avqa ;;
  tiktok) $RUN --dataset tiktok ;;
  all)    $RUN --dataset avqa && $RUN --dataset tiktok ;;
  *)      echo "unknown STEP=$STEP (smoke|avqa|tiktok|all)"; exit 1 ;;
esac
