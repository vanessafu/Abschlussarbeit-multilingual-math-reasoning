#!/usr/bin/env bash
# MGSM (v7-native / v7-en cot_boxed, chat prompt: examples in the system turn, problem in the user turn) on
# Qwen3-4B-Instruct-2507 and its merged MT LoRA models (mt_v1_4bi_*; not merged yet = skipped). Same eval as step 4 of
# scripts/run_mt_lora.sh, without retraining / re-selecting the checkpoint.
#
#   sbatch --time=04:00:00 --job-name=mgsm-4bi scripts/slurm/run.sbatch scripts/run_mgsm_4bi.sh
#   sbatch ... scripts/slurm/run.sbatch env CHAT_USER=task scripts/run_mgsm_4bi.sh   # task stated in the user turn
#
# Results (CHAT_USER=plain): outputs/eval/baselines/v7/Qwen3-4B-Instruct-2507__mgsm,
#   outputs/eval/mt_lora_4b_instruct/<run>/<model>__mgsm
# CHAT_USER=task: outputs/eval/baselines/v7_chat_task/..., outputs/eval/mt_lora_4b_instruct_chat_task/...
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=/home/atuin/b279bb/b279bb39/mmr/checkpoints
CHAT_USER="${CHAT_USER:-plain}"
if [[ $CHAT_USER == plain ]]; then OUT_DIR=outputs/eval/mt_lora_4b_instruct; BASE_DIR=outputs/eval/baselines/v7
else OUT_DIR=outputs/eval/mt_lora_4b_instruct_chat_$CHAT_USER; BASE_DIR=outputs/eval/baselines/v7_chat_$CHAT_USER; fi

run() {  # model, output dir, run name
  mkdir -p "$2/$3"
  python -m mmr.evaluate --config configs/eval_baseline.yaml --set \
    model.path="$1" model.chat_template=true model.chat_user=$CHAT_USER run_name="$3" output_dir="$2" \
    data.test_file=data/test/mgsm/mgsm.jsonl \
    "prompt_versions=[v7-native_cot_boxed,v7-en_cot_boxed]" "languages=[en,de,sw,ha,uzn]" \
    "pivot_languages.en=[de,sw,ha,uzn]" backend_kwargs.max_model_len=8192 generation.max_new_tokens.cot=2560 \
    "metrics=[math_verify,math_verify_robust]" 2>&1 | tee -a "$2/$3/log.txt"
}

run "$MMR_MODEL_ROOT/Qwen3-4B-Instruct-2507" "$BASE_DIR" Qwen3-4B-Instruct-2507__mgsm
for V in all middle outer; do
  M="$CKPT/mt_v1_4bi_$V/Qwen3-4B-Instruct-2507-mt_v1_4bi_$V"
  if [[ -f "$M/config.json" ]]; then run "$M" "$OUT_DIR/mt_v1_4bi_$V" "$(basename "$M")__mgsm"; else echo ">>> $M not merged, skipping"; fi
done
python -m mmr.mt_results --runs_dir "$OUT_DIR" --baseline_dir "$BASE_DIR"
python -m mmr.mt_results --runs_dir "$OUT_DIR" --baseline_dir "$BASE_DIR" \
  --metric acc_math_verify_robust --name results_robust
