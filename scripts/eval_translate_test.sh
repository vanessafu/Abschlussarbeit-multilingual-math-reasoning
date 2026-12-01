#!/usr/bin/env bash
# Translate-test on PolyMath: Qwen3-8B (thinking, as scripts/eval_polymath_thinking.sh: c1, 0.6 / 0.95 / 20, seed 42,
# 32768 new tokens) solves the translations made by scripts/translate_test.py. Only c1-native_cot_boxed: the
# problem text is English (or German, --pivot), so the instruction is in the translation's language
# (mmr.evaluate data.question_lang, from data/test/polymath_tt/<name>/question_lang.json).
#   scripts/eval_translate_test.sh <name> [<solver model dir>]
#   -> outputs/eval/translate_test/<solver>-tt_<name>__polymath-{low,medium}/   (LEVELS="low medium" default)
# LIMIT=N: first N problems (smoke test). Results: python scripts/control_results.py
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; MODEL="${2:-$MMR_MODEL_ROOT/Qwen3-8B}"   # MMR_MODEL_ROOT: scripts/env.sh
DIR="${TT_DIR:-data/test/polymath_tt}/$NAME"; OUT_DIR=${OUT_DIR:-outputs/eval/translate_test}
# languages that were translated + their question_lang overrides
read -r LANGS QL < <(python -c "
import json, sys
q = json.load(open('$DIR/question_lang.json'))
ls = [l for l in ['de', 'sw', 'uzn', 'hsb', 'dsb'] if q.get(l, l) != l]
print(','.join(ls), ' '.join(f'data.question_lang.{l}={q[l]}' for l in ls))")
for LEVEL in ${LEVELS:-low medium}; do
  RUN="$(basename "$MODEL")-tt_${NAME}__polymath-$LEVEL"
  echo ">>> $RUN | $LANGS | $QL | $(date)"
  mkdir -p "$OUT_DIR/$RUN"
  # shellcheck disable=SC2086
  python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
    model.path="$MODEL" model.chat_template=true model.chat_template_kwargs.enable_thinking=true model.think=true \
    run_name="$RUN" output_dir="$OUT_DIR" \
    data.test_file="$DIR/$LEVEL.jsonl" data.limit=${LIMIT:-null} $QL \
    "prompt_versions=[c1-native_cot_boxed]" "languages=[$LANGS]" \
    backend_kwargs.max_model_len=${MAX_MODEL_LEN:-40960} generation.max_new_tokens.cot=${TOKENS:-32768} \
    generation.temperature=0.6 generation.top_p=0.95 generation.top_k=20 \
    "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$OUT_DIR/$RUN/log.txt"
done
