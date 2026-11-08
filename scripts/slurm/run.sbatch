#!/bin/bash -l
# Run any project command on one A100 of Alex. Submit from the repo root:
#   sbatch scripts/slurm/run.sbatch                                   # default: all baselines
#   sbatch scripts/slurm/run.sbatch scripts/run_baselines.sh data.limit=3   # smoke test
#   sbatch scripts/slurm/run.sbatch scripts/eval.sh configs/eval_baseline.yaml
#   sbatch --time=02:00:00 --job-name=mt scripts/slurm/run.sbatch scripts/train_mt.sh configs/train_mt_vi-zh.yaml
#sbatch --job-name=v1-add scripts/slurm/run.sbatch scripts/run_baselines.sh
#sbatch --job-name=v2 scripts/slurm/run.sbatch env PROMPT_SET=v2 scripts/run_baselines.sh
#for s in v3 v4 v5 v6; do sbatch --job-name=$s scripts/slurm/run.sbatch env PROMPT_SET=$s scripts/run_baselines.sh; done

# 80 GB A100s only: add --constraint=a100_80. More GPUs: --gres=gpu:a100:N (16 CPU cores come with each GPU).
#SBATCH --job-name=mmr
#SBATCH --partition=a100
#SBATCH --constraint=a100_80
#SBATCH --gres=gpu:a100:1
#SBATCH --time=9:00:00
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV   # FAU: let srun/accelerate inside the job see the job environment
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh

echo "job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "python: $(command -v python)"

if (( $# == 0 )); then
  set -- scripts/run_baselines.sh
fi
echo ">>> $*"
"$@"
