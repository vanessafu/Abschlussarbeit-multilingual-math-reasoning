#!/usr/bin/env bash
# PolyMath low / medium on Qwen3-4B-Instruct-2507 and its MT LoRA models (dev-chrF++ checkpoint of
# mt_v1_4bi_{all,middle,outer}; a model whose merged dir does not exist yet, e.g. all while training, is skipped,
# re-run later: finished (prompt, language) pairs are kept). As scripts/run_polymath_4b.sh, but with the chat
# template (model.chat_template=true: v7 examples in the system turn, the problem in the user turn), as the
# instruct MGSM eval.
#
#   sbatch --time=05:00:00 --job-name=polymath-4bi scripts/slurm/run.sbatch scripts/run_polymath_4bi.sh
#
# Results: outputs/eval/polymath_4b_instruct/<model>__polymath-<level>/
#   tables: python scripts/polymath_results.py --preset 4bi
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_DIR=outputs/eval/polymath_4b_instruct
CKPT=/home/atuin/b279bb/b279bb39/mmr/checkpoints
BASE="$MMR_MODEL_ROOT/Qwen3-4B-Instruct-2507"

MODELS=("$BASE")
for V in all middle outer; do
  M="$CKPT/mt_v1_4bi_$V/Qwen3-4B-Instruct-2507-mt_v1_4bi_$V"
  if [[ -f "$M/config.json" ]]; then MODELS+=("$M"); else echo ">>> $M not merged yet, skipping"; fi
done

for MODEL in "${MODELS[@]}"; do
  for LEVEL in low medium; do
    if [[ $LEVEL == low ]]; then LANGS=(en de sw ha uzn); TOKENS=2560; else LANGS=(en de sw uzn); TOKENS=4096; fi
    PIVOT=$(IFS=,; echo "${LANGS[*]:1}")
    NAME="$(basename "$MODEL")__polymath-$LEVEL"
    echo ">>> $NAME | $(date)"
    mkdir -p "$OUT_DIR/$NAME"
    python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
      model.path="$MODEL" \
      model.chat_template=true \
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
python scripts/polymath_results.py --preset 4bi
python scripts/polymath_results.py --preset 4bi --metric math_verify_robust
