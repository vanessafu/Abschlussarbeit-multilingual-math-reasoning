#!/usr/bin/env bash
# Large English MR-only runs + "reasoning in the middle, language at the ends" (Helma H100, login node, repo root):
#   1. Qwen3-8B solves the rest of DeepMath (data/train/MR/deepmath_sources_ext.{0..10}.jsonl, scripts/prepare_deepmath.py
#      --exclude) -> deepmath_qwen3-8b_ext.<k>.jsonl, 11 parallel jobs
#   2. MR only on all of it, LoRA on all / outer / inner layers (configs/control/mr_deepmath_all_8b_{all,outer,inner}.yaml),
#      one job trains, a second one selects the checkpoint and runs PolyMath low + medium (24 h limit)
#   3. inner MR, then outer MT + replay trained on top (configs/control/mr_inner_then_mt_8b_outer.yaml)
#   4. inner MR adapter + v3 outer adapter merged without training (scripts/eval_adapter_combo.sh)
#   scripts/run_mr_large.sh          DRY_RUN=1 scripts/run_mr_large.sh (print only)
set -euo pipefail
cd "$(dirname "$0")/.."
SB="${SB:-scripts/slurm/run_helma.sbatch}"; W=/hnvme/workspace/$USER-mmr/checkpoints
sub() { if [[ -n "${DRY_RUN:-}" ]]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
G=()
for k in $(seq 0 10); do
  G+=($(sub --time=24:00:00 --job-name=gen-dm-ext$k "$SB" python scripts/generate_replay.py \
    --src data/train/MR/deepmath_sources_ext.$k.jsonl --out data/train/MR/deepmath_qwen3-8b_ext.$k.jsonl --per_bucket 8000))
done
GEN=$(IFS=:; echo "${G[*]}")
declare -A E
for v in all outer inner; do
  CFG=configs/control/mr_deepmath_all_8b_$v.yaml
  T=$(sub --time=24:00:00 --dependency=afterok:$GEN --job-name=mr-all-$v-train "$SB" \
    accelerate launch --num_processes 1 -m mmr.train --config $CFG)
  E[$v]=$(sub --time=24:00:00 --dependency=afterok:$T --job-name=mr-all-$v-eval "$SB" env SKIP_TRAIN=1 scripts/run_mt_v3_8b.sh $CFG)
  echo "$v: train $T, select + eval ${E[$v]}"
done
CFG=configs/control/mr_inner_then_mt_8b_outer.yaml
T=$(sub --time=24:00:00 --dependency=afterok:${E[inner]} --job-name=inner-then-mt-train "$SB" \
  accelerate launch --num_processes 1 -m mmr.train --config $CFG)
S=$(sub --time=24:00:00 --dependency=afterok:$T --job-name=inner-then-mt-eval "$SB" env SKIP_TRAIN=1 scripts/run_mt_v3_8b.sh $CFG)
C=$(sub --time=12:00:00 --dependency=afterok:${E[inner]} --job-name=combo-inner-outer "$SB" bash -c \
  "B=\$(python -c \"import json; print(json.load(open('$W/mr_deepmath_all_8b_inner/dev_scores.json'))['best'])\") && \
   scripts/eval_adapter_combo.sh $W/mr_deepmath_all_8b_inner/checkpoint-\$B $W/mt_v3_8b_outer/checkpoint-1342 Qwen3-8B-combo_mrinner_mtouter")
echo "generation $GEN | inner -> outer MT: train $T, eval $S | adapter combo $C"
