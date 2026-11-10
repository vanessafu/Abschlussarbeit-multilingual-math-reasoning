#!/usr/bin/env bash
# MT LoRA: train -> pick the checkpoint by dev chrF++ -> evaluate only that one
#   1. train, adapter checkpoint every save_steps (mmr.train)
#   2. chrF++ X -> en on dev v1 for every checkpoint (+ the base model), best one merged (scripts/select_mt_checkpoint.py)
#   3. chrF++ X -> en on FLORES+ devtest (scripts/flores_coverage.py, same 5-shot prompt as the base-model probe)
#   4. MGSM v7-native_cot_boxed + v7-en_cot_boxed, en / de (forgetting) + sw / ha / uzn, math_verify only
#
#   scripts/run_mt_lora.sh configs/train_mt_v1_all.yaml [--set key=value ...]   # --set goes to training
#   SKIP_TRAIN=1 scripts/run_mt_lora.sh configs/train_mt_v1_all.yaml            # checkpoints exist: steps 2-4 only
#
# Results: <output_dir>/dev_chrf.json, results/flores_coverage/<merged>/devtest/, outputs/eval/mt_lora/<run>/<merged>__mgsm/
#   (<run> = basename of output_dir), tables (mmr.mt_results): outputs/eval/mt_lora/results{,_robust}.md (all models vs base)
#   + outputs/eval/mt_lora/<run>/results.md
# Base model for comparison: results/flores_coverage/Qwen__Qwen3-1.7B-Base/devtest, outputs/eval/baselines/v7
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; shift
OUT_DIR="${MT_EVAL_ROOT:-outputs/eval/mt_lora}"   # one base model per root: mmr.mt_results compares all runs in it to one base

# instruct model (model.chat_template: true in the training config): chat prompts for FLORES+ and MGSM too
CHAT=$(python -c "import yaml,sys; print(str(bool(yaml.safe_load(open(sys.argv[1]))['model'].get('chat_template'))).lower())" "$CONFIG")
FLORES_CHAT=(); [[ $CHAT == true ]] && FLORES_CHAT=(--chat)

if [[ -z "${SKIP_TRAIN:-}" ]]; then
  accelerate launch --num_processes 1 -m mmr.train --config "$CONFIG" "$@"
fi
MERGED=$(python scripts/select_mt_checkpoint.py --config "$CONFIG" | tee /dev/stderr | sed -n "s/^MERGED=//p" | tail -n 1)
NAME=$(basename "$MERGED")
EVAL_DIR="$OUT_DIR/$(basename "$(dirname "$MERGED")")"   # one dir per model: all its runs + results.md
echo ">>> evaluating $MERGED ($(cat "$MERGED/selected_checkpoint.txt"))"

python scripts/flores_coverage.py --model "$MERGED" --name "$NAME" --split devtest \
  --langs hau_Latn swh_Latn uzn_Latn "${FLORES_CHAT[@]}"

mkdir -p "$EVAL_DIR/${NAME}__mgsm"
python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
  model.path="$MERGED" \
  model.chat_template=$CHAT \
  run_name="${NAME}__mgsm" \
  output_dir="$EVAL_DIR" \
  data.test_file=data/test/mgsm/mgsm.jsonl \
  "prompt_versions=[v7-native_cot_boxed,v7-en_cot_boxed]" \
  "languages=[en,de,sw,ha,uzn]" \
  "pivot_languages.en=[de,sw,ha,uzn]" \
  backend_kwargs.max_model_len=8192 \
  generation.max_new_tokens.cot=2560 \
  "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$EVAL_DIR/${NAME}__mgsm/log.txt"
python -m mmr.mt_results --runs_dir "$OUT_DIR" --baseline_dir outputs/eval/baselines/v7
python -m mmr.mt_results --runs_dir "$OUT_DIR" --baseline_dir outputs/eval/baselines/v7 \
  --metric acc_math_verify_robust --name results_robust
