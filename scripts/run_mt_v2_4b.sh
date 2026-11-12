#!/usr/bin/env bash
# MT LoRA v2 on Qwen3-4B-Base (configs/train_mt_v2_4b_{all,outer}.yaml): sw/uz -> en, hsb/dsb -> de, 5-shot
#   1. train, adapter checkpoint every 200 steps (mmr.train)
#   2. dev chrF++ for the base model + every checkpoint, best one merged (scripts/select_mt_checkpoint.py, dev_sets)
#   3. PolyMath low + medium, v7-native_cot_boxed + v7-en_cot_boxed, en de sw uzn hsb dsb (hsb / dsb exemplars:
#      data/test/mgsm/{hsb,dsb}.fewshot.jsonl), math_verify + math_verify_robust
#   sbatch --time=12:00:00 --job-name=mt2-4b-all scripts/slurm/run.sbatch scripts/run_mt_v2_4b.sh configs/train_mt_v2_4b_all.yaml
#   SKIP_TRAIN=1: checkpoints exist, steps 2-3 only. Base model: scripts/run_polymath_4b_v2_base.sh
# Results: outputs/eval/polymath_4b_v2/<model>__polymath-{low,medium}/, tables results/qwen4b-v2-{low,medium}*.md
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; shift
if [[ -z "${SKIP_TRAIN:-}" ]]; then
  accelerate launch --num_processes 1 -m mmr.train --config "$CONFIG" "$@"
fi
MERGED=$(python scripts/select_mt_checkpoint.py --config "$CONFIG" | tee /dev/stderr | sed -n "s/^MERGED=//p" | tail -n 1)
echo ">>> evaluating $MERGED ($(cat "$MERGED/selected_checkpoint.txt"))"
scripts/eval_polymath_4b_v2.sh "$MERGED"
python scripts/polymath_results.py --preset 4b_v2
python scripts/polymath_results.py --preset 4b_v2 --metric math_verify_robust
