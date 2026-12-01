#!/usr/bin/env bash
# PolyMath-medium on a Qwen3 model in thinking mode (no LoRA): en de sw uzn hsb dsb, prompt set c1 (zero-shot chat,
# as gpt-oss: c1-native_cot_boxed on all languages, c1-en_cot_boxed on the non-English ones), chat template with
# enable_thinking=true , sampling as recommended by Qwen
# for thinking mode (temperature 0.6, top_p 0.95, top_k 20, seed 42; greedy leads to endless repetitions),
# max 32768 new tokens; strict = the \boxed answer after </think> (mmr.scoring.split_reasoning).
#   scripts/eval_polymath_thinking.sh <model dir>   -> outputs/eval/polymath_thinking/<basename>__polymath-medium/
#   sbatch --time=12:00:00 --job-name=pm-think-8b scripts/slurm/run.sbatch scripts/eval_polymath_thinking.sh \
#       /home/atuin/b279bb/b279bb39/mmr/models/Qwen3-8B
#   LEVELS="low medium" for both levels
#   SEED=43: another sampling seed (default 42 = the runs everything else uses) -> <basename>__polymath-<level>__seed43/
#   (multi-seed eval: scripts/eval_seeds.sh, tables: scripts/seed_results.py)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; OUT_DIR=${OUT_DIR:-outputs/eval/polymath_thinking}
for LEVEL in ${LEVELS:-medium}; do
  NAME="$(basename "$MODEL")__polymath-$LEVEL"
  [[ -n "${SEED:-}" && "$SEED" != 42 ]] && NAME="${NAME}__seed$SEED"
  echo ">>> $NAME | $(date)"
  mkdir -p "$OUT_DIR/$NAME"
  python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
    model.path="$MODEL" model.chat_template=true model.chat_template_kwargs.enable_thinking=true model.think=true \
    run_name="$NAME" output_dir="$OUT_DIR" \
    data.test_file="data/test/polymath/$LEVEL.jsonl" \
    "prompt_versions=[c1-native_cot_boxed,c1-en_cot_boxed]" \
    "languages=[en,de,sw,uzn,hsb,dsb]" "pivot_languages.en=[de,sw,uzn,hsb,dsb]" \
    backend_kwargs.max_model_len=${MAX_MODEL_LEN:-40960} generation.max_new_tokens.cot=${TOKENS:-32768} \
    generation.temperature=0.6 generation.top_p=0.95 generation.top_k=20 generation.seed=${SEED:-42} \
    "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$OUT_DIR/$NAME/log.txt"
done
