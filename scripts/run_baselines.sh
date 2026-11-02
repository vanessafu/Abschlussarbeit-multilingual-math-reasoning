#!/usr/bin/env bash
# Baselines: 3 base models x test-file settings for one prompt set, then one results table
# (+ MCLM = m-imo + mt-aime2024 + mt-math100 pooled, see mmr.results).
#
#   scripts/run_baselines.sh                    # prompt set v1 (zero-shot); only missing results are run
#   PROMPT_SET=v2 scripts/run_baselines.sh      # prompt set v2 (two-shot, reasoning in the problem language)
#   PROMPT_SET=v3 scripts/run_baselines.sh      # v3-v6: ablations of v2, math_latex test files + BenchMAX,
#                                               # no native direct versions, math_verify only
#   PROMPT_SET=v7 scripts/run_baselines.sh      # MGSM en/de/sw/ha/uzn, 8-shot MGSM exemplars, Qwen3-1.7B/4B-Base,
#                                               # native_direct_boxed / native_cot_boxed / en_cot_boxed, math_verify only
#   FORCE=1 scripts/run_baselines.sh            # re-run everything
#   OUT_DIR=outputs/eval/smoke scripts/run_baselines.sh data.limit=3   # smoke test, kept apart so the
#                                                                     # full run doesn't count it as done
#
# Prompt versions are "<set>-<instruction>_<variant>" (src/mmr/prompts/). Versions instructed in Chinese
# (zh_*) run on Vietnamese only (pivot_languages in the config).
# Results: $OUT_DIR/<model>__<test_file>/  +  $OUT_DIR/results.md   (OUT_DIR default: outputs/eval/baselines/<set>)
set -uo pipefail
cd "$(dirname "$0")/.."

CONFIG=configs/eval_baseline.yaml
PROMPT_SET="${PROMPT_SET:-v1}"
OUT_DIR="${OUT_DIR:-outputs/eval/baselines/$PROMPT_SET}"
# Same generation budget for all models so they are comparable. Qwen2.5-Math-7B has a 4096-token
# context: v1 prompts are <= ~1.0k tokens -> 3072 new tokens; v2 prompts (two examples) <= ~1.4k -> 2560.
case "$PROMPT_SET" in
  v1) COT_TOKENS=3072 ;;
  v2|v3|v4|v5|v6) COT_TOKENS=2560 ;;
  v7) COT_TOKENS=2560 ;;  # MGSM 8-shot prompts <= ~1.6k tokens (ha)
  *) echo "unknown PROMPT_SET=$PROMPT_SET (v1 | v2 | v3 | v4 | v5 | v6 | v7)"; exit 1 ;;
esac
METRICS="[em,math_verify]"
EXTRA=()  # further --set overrides of a prompt set

# model id | max_model_len
MODELS=(
  "Qwen/Qwen3-1.7B-Base|8192"
  "Qwen/Qwen2.5-7B|8192"
  "Qwen/Qwen2.5-Math-7B|4096"
)

# Full-LaTeX test files only get the boxed (LaTeX-answer) variants.
ALL="native_direct,native_cot,native_direct_boxed,native_cot_boxed,en_direct,en_cot,en_direct_boxed,en_cot_boxed,zh_direct,zh_cot,zh_direct_boxed,zh_cot_boxed"
BOXED="native_direct_boxed,native_cot_boxed,en_direct_boxed,en_cot_boxed,zh_direct_boxed,zh_cot_boxed"

# test file | variants
SETTINGS=(
  "data/test/m-imo/m-imo.v2_full_latex.jsonl|$BOXED"
  "data/test/m-imo/m-imo.v3_math_latex.jsonl|$ALL"
  "data/test/benchmax-math/benchmax-math.fixed_with_uk.jsonl|$ALL"
  "data/test/m-imo/m-imo.v1_fixed.jsonl|$ALL"
  "data/test/mt-aime2024/mt-aime2024.v2_full_latex.jsonl|$BOXED"
  "data/test/mt-aime2024/mt-aime2024.v3_math_latex.jsonl|$ALL"
  "data/test/mt-aime2024/mt-aime2024.v1_fixed.jsonl|$ALL"
  "data/test/mt-math100/mt-math100.v2_full_latex.jsonl|$BOXED"
  "data/test/mt-math100/mt-math100.v3_math_latex.jsonl|$ALL"
  "data/test/mt-math100/mt-math100.v1_fixed.jsonl|$ALL"
)

# v3-v6 (ablations of v2): one LaTeX variant per dataset, solution-language settings only, math_verify only.
if [[ "$PROMPT_SET" =~ ^v[3-6]$ ]]; then
  ABLATION="native_cot,native_cot_boxed,en_direct,en_cot,en_direct_boxed,en_cot_boxed,zh_direct,zh_cot,zh_direct_boxed,zh_cot_boxed"
  SETTINGS=(
    "data/test/benchmax-math/benchmax-math.fixed_with_uk.jsonl|$ABLATION"
    "data/test/m-imo/m-imo.v3_math_latex.jsonl|$ABLATION"
    "data/test/mt-aime2024/mt-aime2024.v3_math_latex.jsonl|$ABLATION"
    "data/test/mt-math100/mt-math100.v3_math_latex.jsonl|$ABLATION"
  )
  METRICS="[math_verify]"
fi

# v7: parallel MGSM (en, de, sw, ha, uzn). The English-instructed version runs on de/sw/ha/uzn only (on en it is
# the native prompt). Qwen3-4B-Base is a local copy (scripts/env.sh: MMR_MODEL_ROOT).
if [[ "$PROMPT_SET" == v7 ]]; then
  MODELS=(
    "Qwen/Qwen3-1.7B-Base|8192"
    "$MMR_MODEL_ROOT/Qwen3-4B-Base|8192"
  )
  SETTINGS=("data/test/mgsm/mgsm.jsonl|native_direct_boxed,native_cot_boxed,en_cot_boxed")
  METRICS="[math_verify]"
  EXTRA=("languages=[en,de,sw,ha,uzn]" "pivot_languages.en=[de,sw,ha,uzn]")
fi

FAILED=()
for m in "${MODELS[@]}"; do
  IFS="|" read -r MODEL MAX_LEN <<< "$m"
  for s in "${SETTINGS[@]}"; do
    IFS="|" read -r TEST_FILE VARIANTS <<< "$s"
    RUN_NAME="$(basename "$MODEL")__$(basename "$TEST_FILE" .jsonl)"
    VERSIONS="[$(sed "s/\([^,]*\)/$PROMPT_SET-\1/g" <<< "$VARIANTS")]"   # native_cot -> v1-native_cot

    echo ">>> $RUN_NAME ($PROMPT_SET)"
    mkdir -p "$OUT_DIR/$RUN_NAME"
    python -m mmr.evaluate --config "$CONFIG" --set \
      model.path="$MODEL" \
      run_name="$RUN_NAME" \
      output_dir="$OUT_DIR" \
      data.test_file="$TEST_FILE" \
      "prompt_versions=$VERSIONS" \
      backend_kwargs.max_model_len="$MAX_LEN" \
      generation.max_new_tokens.cot="$COT_TOKENS" \
      "metrics=$METRICS" \
      overwrite="${FORCE:+true}" \
      "${EXTRA[@]}" \
      "$@" 2>&1 | tee -a "$OUT_DIR/$RUN_NAME/log.txt"
    [[ ${PIPESTATUS[0]} -eq 0 ]] || FAILED+=("$RUN_NAME")
  done
done

python -m mmr.results --runs_dir "$OUT_DIR" --metrics $(tr -d '[]' <<< "$METRICS" | sed 's/[^,]*/acc_&/g; s/,/ /g')
if (( ${#FAILED[@]} )); then
  echo "FAILED runs: ${FAILED[*]} (see $OUT_DIR/<run>/log.txt)"
  exit 1
fi
