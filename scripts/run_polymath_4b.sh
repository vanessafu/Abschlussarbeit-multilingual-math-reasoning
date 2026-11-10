#!/usr/bin/env bash
# PolyMath low / medium (data/test/polymath, scripts/prepare_polymath.py) on Qwen3-4B-Base and its MT LoRA models:
# the dev-chrF++ checkpoint of mt_v1_4b_{all,middle,outer} + the final step where it differs (middle: 1800 vs 1875).
# Same prompts and scoring as the MGSM eval in scripts/run_mt_lora.sh (v7 native / en, math_verify).
#   low:    en de sw ha uzn, max 2560 new tokens (as MGSM)
#   medium: en de sw uzn,    max 4096 new tokens (longer solutions)
#
#   sbatch --time=04:00:00 --job-name=polymath-4b scripts/slurm/run.sbatch scripts/run_polymath_4b.sh
#
# Results: outputs/eval/polymath_4b/<model>__polymath-<level>/, tables (scripts/polymath_results.py):
#   results/qwen4b-low-include-ha.md, results/qwen4b-medium.md
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_DIR=outputs/eval/polymath_4b
CKPT=/home/atuin/b279bb/b279bb39/mmr/checkpoints
BASE="$MMR_MODEL_ROOT/Qwen3-4B-Base"
TMP="${TMPDIR:-/tmp}/polymath_4b.$$"
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT

# final step of middle is not merged on disk: merge into node-local $TMPDIR (8 GB, too much for $HOME)
MIDDLE_FINAL="$TMP/Qwen3-4B-Base-mt_v1_4b_middle-step1875"
python -c "import sys; from mmr.train import merge_lora; merge_lora(*sys.argv[1:])" \
  "$BASE" "$CKPT/mt_v1_4b_middle/checkpoint-1875" "$MIDDLE_FINAL"

MODELS=(
  "$BASE"
  "$CKPT/mt_v1_4b_all/Qwen3-4B-Base-mt_v1_4b_all"
  "$CKPT/mt_v1_4b_middle/Qwen3-4B-Base-mt_v1_4b_middle"
  "$MIDDLE_FINAL"
  "$CKPT/mt_v1_4b_outer/Qwen3-4B-Base-mt_v1_4b_outer"
)

for MODEL in "${MODELS[@]}"; do
  for LEVEL in low medium; do
    if [[ $LEVEL == low ]]; then LANGS=(en de sw ha uzn); TOKENS=2560; else LANGS=(en de sw uzn); TOKENS=4096; fi
    PIVOT=$(IFS=,; echo "${LANGS[*]:1}")
    NAME="$(basename "$MODEL")__polymath-$LEVEL"
    echo ">>> $NAME | $(date)"
    mkdir -p "$OUT_DIR/$NAME"
    python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
      model.path="$MODEL" \
      run_name="$NAME" \
      output_dir="$OUT_DIR" \
      data.test_file="data/test/polymath/$LEVEL.jsonl" \
      "prompt_versions=[v7-native_cot_boxed,v7-en_cot_boxed]" \
      "languages=[$(IFS=,; echo "${LANGS[*]}")]" \
      "pivot_languages.en=[$PIVOT]" \
      backend_kwargs.max_model_len=8192 \
      generation.max_new_tokens.cot=$TOKENS \
      "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$OUT_DIR/$NAME/log.txt"
  done
done
python scripts/polymath_results.py
