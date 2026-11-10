#!/usr/bin/env bash
# PolyMath low + medium (data/test/polymath) on gpt-oss-20b or a merged MT LoRA model of it: en de sw uzn hsb dsb,
# prompt set c1 (zero-shot chat: c1-native_cot_boxed on all languages, c1-en_cot_boxed on the non-English ones),
# gpt-oss chat template, reasoning effort low, greedy, max 8192 new tokens; math_verify + math_verify_robust
# (strict = the final-channel answer only, mmr.evaluate).
#   scripts/eval_polymath_goss.sh <model dir> <name>      -> outputs/eval/polymath_goss/<name>__polymath-{low,medium}/
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; NAME="$2"
OUT_DIR=outputs/eval/polymath_goss
for LEVEL in low medium; do
  RUN="${NAME}__polymath-$LEVEL"
  echo ">>> $RUN | $(date)"
  mkdir -p "$OUT_DIR/$RUN"
  python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
    model.path="$MODEL" model.chat_template=true model.chat_template_kwargs.reasoning_effort=low \
    run_name="$RUN" output_dir="$OUT_DIR" \
    data.test_file="data/test/polymath/$LEVEL.jsonl" \
    "prompt_versions=[c1-native_cot_boxed,c1-en_cot_boxed]" \
    "languages=[en,de,sw,uzn,hsb,dsb]" "pivot_languages.en=[de,sw,uzn,hsb,dsb]" \
    backend_kwargs.max_model_len=10240 generation.max_new_tokens.cot=8192 generation.skip_special_tokens=false \
    "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$OUT_DIR/$RUN/log.txt"
done
