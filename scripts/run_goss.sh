#!/usr/bin/env bash
# MT LoRA on gpt-oss-20b (configs/train_mt_goss_{all,middle,outer}.yaml):
#   1. train, LoRA adapter every save_steps (not merged; mmr.train)
#   2. dev chrF++ of the base model (step 0) and every adapter, transformers + PEFT (scripts/goss_dev_chrf.py):
#      training-curve diagnostic only
#   3. final adapter merged into node-local $TMPDIR (bf16, ~42 GB), PolyMath low + medium
#      (scripts/eval_polymath_goss.sh), merged model deleted
#   sbatch --time=24:00:00 --job-name=goss-all scripts/slurm/run.sbatch scripts/run_goss.sh configs/train_mt_goss_all.yaml
#   SKIP_TRAIN=1 / SKIP_DEV=1 skip steps 1 / 2; extra args go to training (--set key=value ...)
#   dev chrF++ (~3 h for 11 checkpoints) as its own job after training, so a run fits into 24 h:
#     A=$(sbatch --parsable --time=24:00:00 --job-name=goss-all scripts/slurm/run.sbatch env SKIP_DEV=1 scripts/run_goss.sh configs/train_mt_goss_all.yaml)
#     sbatch --dependency=afterok:$A --time=06:00:00 --job-name=goss-all-dev scripts/slurm/run.sbatch python scripts/goss_dev_chrf.py --config configs/train_mt_goss_all.yaml
# Base model: scripts/run_goss_baseline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; shift
read -r OUT BASE < <(python -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); print(c['output_dir'], c['model']['path'])" "$CONFIG")
RUN=$(basename "$OUT")

if [[ -z "${SKIP_TRAIN:-}" ]]; then
  echo ">>> train $CONFIG | $(date)"
  accelerate launch --num_processes 1 -m mmr.train --config "$CONFIG" "$@"
fi
if [[ -z "${SKIP_DEV:-}" ]]; then
  echo ">>> dev chrF++ | $(date)"
  python scripts/goss_dev_chrf.py --config "$CONFIG"
fi

MERGED="${TMPDIR:-/tmp}/$(basename "$BASE")-$RUN"
trap 'rm -rf "$MERGED"' EXIT
echo ">>> merge $OUT -> $MERGED | $(date)"
python -c "import sys; from mmr.train import merge_lora; merge_lora(*sys.argv[1:])" "$BASE" "$OUT" "$MERGED"
scripts/eval_polymath_goss.sh "$MERGED" "$(basename "$MERGED")"
python scripts/goss_results.py
