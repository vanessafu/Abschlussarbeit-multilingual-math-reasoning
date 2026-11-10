#!/usr/bin/env bash
# MGSM on intermediate MT LoRA checkpoints: how forgetting (en / de) and transfer (sw / ha / uzn) grow with steps.
# Same evaluation as step 4 of scripts/run_mt_lora.sh. Each checkpoint is merged into node-local $TMPDIR
# (6.5 GB per model, too much for the $HOME quota), evaluated, then deleted.
#
#   scripts/run_mt_ckpt_mgsm.sh configs/train_mt_v1_all.yaml 200 400 600 800 1200
#
# Results: outputs/eval/mt_lora/<run>/<base>-<run>-step<N>__mgsm/ (<run> = basename of output_dir; step 0 =
# outputs/eval/baselines/v7, final step = outputs/eval/mt_lora/<run>/<base>-<run>__mgsm)
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; shift
OUT_DIR=outputs/eval/mt_lora

read -r RUN BASE < <(python -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); print(c['output_dir'], c['model']['path'])" "$CONFIG")
EVAL_DIR="$OUT_DIR/$(basename "$RUN")"   # one dir per model, as in scripts/run_mt_lora.sh
TMP="${TMPDIR:-/tmp}/mt_ckpt_mgsm.$$"
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT

for STEP in "$@"; do
  NAME="$(basename "$BASE")-$(basename "$RUN")-step$STEP"
  if [[ -f "$EVAL_DIR/${NAME}__mgsm/summary.json" ]]; then
    echo ">>> $NAME already evaluated, skipping"; continue
  fi
  MERGED="$TMP/$NAME"
  echo ">>> merging $RUN/checkpoint-$STEP -> $MERGED | $(date)"
  python -c "import sys; from mmr.train import merge_lora; merge_lora(*sys.argv[1:])" "$BASE" "$RUN/checkpoint-$STEP" "$MERGED"

  mkdir -p "$EVAL_DIR/${NAME}__mgsm"
  python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
    model.path="$MERGED" \
    run_name="${NAME}__mgsm" \
    output_dir="$EVAL_DIR" \
    data.test_file=data/test/mgsm/mgsm.jsonl \
    "prompt_versions=[v7-native_cot_boxed,v7-en_cot_boxed]" \
    "languages=[en,de,sw,ha,uzn]" \
    "pivot_languages.en=[de,sw,ha,uzn]" \
    backend_kwargs.max_model_len=8192 \
    generation.max_new_tokens.cot=2560 \
    "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$EVAL_DIR/${NAME}__mgsm/log.txt"
  rm -rf "$MERGED"
done
python -m mmr.mt_results --runs_dir "$OUT_DIR" --baseline_dir outputs/eval/baselines/v7
