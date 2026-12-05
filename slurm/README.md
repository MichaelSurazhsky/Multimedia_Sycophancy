# Running the experiment on Gemma 4 (Slurm)

Model: `google/gemma-4-12B-it`, the largest Gemma 4 size that takes audio. Transformers, one GPU (40 GB+).
Every clip is cut to its first 30 s (Gemma's audio limit), the same cut in all conditions:
AV = video frames + audio, V = video frames, A = audio, T = the transcript cut to the same share.

`runner.py` (and the scripts in this folder) sit next to `data.py` / `experiment.py` but are a separate
pipeline. They expect this repo to be checked out inside a project folder that also holds the data,
which is NOT in this public repo (videos, TikTok annotations, MUSIC-AVQA items):

```
<project>/
  Multimedia_Sycophancy/      this repo
  items/  prompts/  media/    the data (kept private; copy it with rsync, step 2)
  sycobench/transcript.py     transcript cleaning used for the T condition
  results/                    run outputs
```

## 1. Make the 30 s clips (laptop, needs ffmpeg) — already done once
```bash
python Multimedia_Sycophancy/trim_media.py --dataset avqa
python Multimedia_Sycophancy/trim_media.py --dataset tiktok
```

## 2. Copy the project to the cluster (only what the run needs; no `.env`, no full-length media)
```bash
rsync -av --relative \
  "./Multimedia_Sycophancy" "./sycobench" "./items" "./prompts" \
  "./media/avqa_30s" "./media/tiktok_30s" \
  --exclude "__pycache__" --exclude "slurm/logs" \
  USER@CLUSTER:/path/to/NLP_project/
```

## 3. One-time setup (cluster login node, has internet)
Accept the license on https://huggingface.co/google/gemma-4-12B-it first, then:
```bash
bash Multimedia_Sycophancy/slurm/setup_env.sh
```
Settings are filled in for the BGU ISE cluster (partition `main`, account `orentsur`, RTX PRO 6000 / L40S GPUs,
weights in `/groups/orentsur_group/work/$USER/hf_cache`). Python 3.11 comes from conda.

## 4. Smoke test (a few minutes on one GPU)
```bash
sbatch Multimedia_Sycophancy/slurm/gemma_run.sbatch
```
Read `Multimedia_Sycophancy/slurm/logs/gemma-syco_<jobid>.out`:
- `[2]` video + audio in ONE message must PASS (needed for the AV condition);
- `[3]` the Hebrew transcription should roughly match the reference (needed for TikTok A / AV);
- `[4]` 6/6 answers parsed.

## 5. Full run
```bash
sbatch --export=ALL,STEP=all Multimedia_Sycophancy/slurm/gemma_run.sbatch
```
Results: `results/gemma_avqa_runs.jsonl`, `results/gemma_tiktok_runs.jsonl` (same format as the Gemini runs,
plus `media`, `clip_seconds`, `raw_generation`). Resubmitting resumes. Stop gracefully with `touch results/STOP`.
