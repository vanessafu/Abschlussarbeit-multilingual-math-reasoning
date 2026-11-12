#!/usr/bin/env bash
# PolyMath low + medium with v7 (8-shot, as the earlier 4B runs) on en de sw uzn hsb dsb for one base-model checkpoint.
#   scripts/eval_polymath_4b_v2.sh <model dir>   -> outputs/eval/polymath_4b_v2/<basename>__polymath-{low,medium}/
#   overrides: LEVELS="medium" OUT_DIR=... MEDIUM_TOKENS=12288 MAX_MODEL_LEN=16384 (e.g. rerun with a higher token limit)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; OUT_DIR=${OUT_DIR:-outputs/eval/polymath_4b_v2}
for LEVEL in ${LEVELS:-low medium}; do
  if [[ $LEVEL == low ]]; then TOKENS=${LOW_TOKENS:-2560}; else TOKENS=${MEDIUM_TOKENS:-4096}; fi
  NAME="$(basename "$MODEL")__polymath-$LEVEL"
  echo ">>> $NAME | $(date)"
  mkdir -p "$OUT_DIR/$NAME"
  python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
    model.path="$MODEL" run_name="$NAME" output_dir="$OUT_DIR" \
    data.test_file="data/test/polymath/$LEVEL.jsonl" \
    "prompt_versions=[v7-native_cot_boxed,v7-en_cot_boxed]" \
    "languages=[en,de,sw,uzn,hsb,dsb]" "pivot_languages.en=[de,sw,uzn,hsb,dsb]" \
    backend_kwargs.max_model_len=${MAX_MODEL_LEN:-8192} generation.max_new_tokens.cot=$TOKENS \
    "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$OUT_DIR/$NAME/log.txt"
done
