#!/usr/bin/env bash
# Baselines: 3 base models x test-file settings, then one results table
# (+ MCLM = m-imo + mt-aime2024 + mt-math100 pooled, see mmr.results).
#
#   scripts/run_baselines.sh                    # full run (finished runs are skipped)
#   FORCE=1 scripts/run_baselines.sh            # re-run everything
#   OUT_DIR=outputs/eval/smoke scripts/run_baselines.sh data.limit=3   # smoke test, kept apart so the
#                                                                     # full run doesn't skip it as done
#
# Results: $OUT_DIR/<model>__<test_file>/  +  $OUT_DIR/results.md   (OUT_DIR default: outputs/eval/baselines)
set -uo pipefail
cd "$(dirname "$0")/.."

CONFIG=configs/eval_baseline.yaml
OUT_DIR="${OUT_DIR:-outputs/eval/baselines}"
# Same generation budget for all models so they are comparable. Qwen2.5-Math-7B has a 4096-token
# context; prompts are < ~1k tokens, so CoT gets 3072 new tokens everywhere.
COT_TOKENS=3072

# model id | max_model_len
MODELS=(
  "Qwen/Qwen3-1.7B-Base|8192"
  "Qwen/Qwen2.5-7B|8192"
  "Qwen/Qwen2.5-Math-7B|4096"
)

# test file | prompt versions
SETTINGS=(
  "data/test/m-imo/m-imo.v2_full_latex.jsonl|[v3_native_direct_boxed,v2_native_cot_boxed,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/m-imo/m-imo.v3_math_latex.jsonl|[v1_native_direct,v2_native_cot_boxed,v3_native_direct_boxed,v4_en_direct,v5_en_cot,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/benchmax-math/benchmax-math.fixed_with_uk.jsonl|[v1_native_direct,v2_native_cot_boxed,v3_native_direct_boxed,v4_en_direct,v5_en_cot,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/m-imo/m-imo.v1_fixed.jsonl|[v1_native_direct,v2_native_cot_boxed,v3_native_direct_boxed,v4_en_direct,v5_en_cot,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/mt-aime2024/mt-aime2024.v2_full_latex.jsonl|[v3_native_direct_boxed,v2_native_cot_boxed,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/mt-aime2024/mt-aime2024.v3_math_latex.jsonl|[v1_native_direct,v2_native_cot_boxed,v3_native_direct_boxed,v4_en_direct,v5_en_cot,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/mt-aime2024/mt-aime2024.v1_fixed.jsonl|[v1_native_direct,v2_native_cot_boxed,v3_native_direct_boxed,v4_en_direct,v5_en_cot,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/mt-math100/mt-math100.v2_full_latex.jsonl|[v3_native_direct_boxed,v2_native_cot_boxed,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/mt-math100/mt-math100.v3_math_latex.jsonl|[v1_native_direct,v2_native_cot_boxed,v3_native_direct_boxed,v4_en_direct,v5_en_cot,v6_en_direct_boxed,v7_en_cot_boxed]"
  "data/test/mt-math100/mt-math100.v1_fixed.jsonl|[v1_native_direct,v2_native_cot_boxed,v3_native_direct_boxed,v4_en_direct,v5_en_cot,v6_en_direct_boxed,v7_en_cot_boxed]"
)

FAILED=()
for m in "${MODELS[@]}"; do
  IFS="|" read -r MODEL MAX_LEN <<< "$m"
  for s in "${SETTINGS[@]}"; do
    IFS="|" read -r TEST_FILE VERSIONS <<< "$s"
    RUN_NAME="$(basename "$MODEL")__$(basename "$TEST_FILE" .jsonl)"

    if [[ -f "$OUT_DIR/$RUN_NAME/summary.json" && -z "${FORCE:-}" ]]; then
      echo ">>> skip $RUN_NAME (already done; FORCE=1 to re-run)"
      continue
    fi
    echo ">>> $RUN_NAME"
    mkdir -p "$OUT_DIR/$RUN_NAME"
    python -m mmr.evaluate --config "$CONFIG" --set \
      model.path="$MODEL" \
      run_name="$RUN_NAME" \
      output_dir="$OUT_DIR" \
      data.test_file="$TEST_FILE" \
      "prompt_versions=$VERSIONS" \
      backend_kwargs.max_model_len="$MAX_LEN" \
      generation.max_new_tokens.cot="$COT_TOKENS" \
      "$@" 2>&1 | tee "$OUT_DIR/$RUN_NAME/log.txt"
    [[ ${PIPESTATUS[0]} -eq 0 ]] || FAILED+=("$RUN_NAME")
  done
done

python -m mmr.results --runs_dir "$OUT_DIR"
if (( ${#FAILED[@]} )); then
  echo "FAILED runs: ${FAILED[*]} (see $OUT_DIR/<run>/log.txt)"
  exit 1
fi
