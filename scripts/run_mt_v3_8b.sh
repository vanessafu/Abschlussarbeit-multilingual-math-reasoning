#!/usr/bin/env bash
# MT LoRA v3 on Qwen3-8B (configs/train_mt_v3_8b_{all,outer}.yaml): zero-shot non-thinking chat MT + self-distilled
# thinking-mode math replay (data/train/MR/replay_qwen3-8b.jsonl, scripts/generate_replay.py)
#   1. train, adapter checkpoint every 200 steps (mmr.train)
#   2. dev chrF++ + dev MR (MGSM 125-249, thinking) for the base model + every checkpoint, best one merged
#      (scripts/select_checkpoint_mt_mr.py)
#   3. PolyMath low + medium in thinking mode (scripts/eval_polymath_thinking.sh, c1, en de sw uzn hsb dsb)
#   sbatch --time=24:00:00 --job-name=mt3-8b-all scripts/slurm/run.sbatch scripts/run_mt_v3_8b.sh configs/train_mt_v3_8b_all.yaml
#   SKIP_TRAIN=1: checkpoints exist, steps 2-3 only. EVAL_LEVELS="low" (default "low medium"): PolyMath levels.
#   DELETE_MERGED=1: delete the merged model (~16 GB) after the eval (the adapters stay; layer ablation).
# Results: outputs/eval/polymath_thinking/Qwen3-8B-mt_v3_8b_<variant>__polymath-{low,medium}/,
#   tables: python scripts/polymath_thinking_compare.py
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; shift
if [[ -z "${SKIP_TRAIN:-}" ]]; then
  accelerate launch --num_processes 1 -m mmr.train --config "$CONFIG" "$@"
fi
MERGED=$(python scripts/select_checkpoint_mt_mr.py --config "$CONFIG" | tee /dev/stderr | sed -n "s/^MERGED=//p" | tail -n 1)
echo ">>> evaluating $MERGED ($(cat "$MERGED/selected_checkpoint.txt"))"
LEVELS="${EVAL_LEVELS:-low medium}" scripts/eval_polymath_thinking.sh "$MERGED"
if [[ -n "${DELETE_MERGED:-}" && -f "$MERGED/selected_checkpoint.txt" ]]; then
  cp "$MERGED/selected_checkpoint.txt" "$(dirname "$MERGED")/selected_checkpoint.txt"
  rm -rf "${MERGED:?}"
fi
