#!/usr/bin/env bash
# Control experiments for MT LoRA v3 outer on Qwen3-8B (thinking eval). Submits everything with Slurm dependencies
# (run on the login node from the repo root):
#   scripts/run_controls.sh            # smoke job first, then all experiments (afterok on the smoke job)
#   scripts/run_controls.sh smoke      # only the smoke job: every new code path on a few rows (outputs in $SMOKE)
#   SB=scripts/slurm/run.sbatch scripts/run_controls.sh   # Alex A100 instead of Helma H200 (default)
#
# 1a  MR only, replay        configs/control/mr_replay_8b_outer.yaml         (v3 outer without MT)
# 1b  MR only, DeepMath en   configs/control/mr_deepmath_8b_outer.yaml       (after the DeepMath generation)
# 2B  translate, then MR     configs/control/mt_only_8b_outer.yaml -> configs/control/mt_only_then_deepmath_8b_outer.yaml
# 2A  translate-test         scripts/translate_test.py + scripts/eval_translate_test.sh: NLLB-200 3.3B, Qwen3-8B,
#                            MT LoRA v3 outer (-> en, and -> its training pivot: hsb / dsb -> de)
# DeepMath data: data/train/MR/deepmath_sources.{0,1}.jsonl (scripts/prepare_deepmath.py, login node), solved by
# Qwen3-8B in two parallel jobs (scripts/generate_replay.py, <= 4000 kept each) -> deepmath_qwen3-8b.{0,1}.jsonl
# Results: python scripts/control_results.py -> outputs/eval/control_results.md
set -euo pipefail
cd "$(dirname "$0")/.."
SB="${SB:-scripts/slurm/run_helma.sbatch}"
# models / checkpoints: Helma workspace (compute nodes there do not see /home/atuin), else atuin (Alex)
ROOT=/hnvme/workspace/$USER-mmr; [[ -d $ROOT ]] || ROOT=/home/atuin/b279bb/$USER/mmr
MT3=$ROOT/checkpoints/mt_v3_8b_outer/Qwen3-8B-mt_v3_8b_outer
sub() { sbatch --parsable "$@"; }

SMOKE=${SMOKE:-outputs/smoke_controls}
rm -rf "$SMOKE"
SM=$(sub --time=01:30:00 --job-name=ctl-smoke "$SB" bash -c "set -euxo pipefail
  python scripts/translate_test.py --translator nllb --limit 3 --out_dir $SMOKE/tt
  python scripts/translate_test.py --translator qwen --name qwen3-8b --limit 3 --out_dir $SMOKE/tt
  python scripts/translate_test.py --translator qwen --name mt_v3_8b_outer-pivot --pivot --model $MT3 --limit 3 --out_dir $SMOKE/tt
  python scripts/generate_replay.py --src data/train/MR/deepmath_sources.0.jsonl --limit 8 --per_bucket 4000 \
    --out $SMOKE/deepmath_qwen3-8b.0.jsonl
  accelerate launch --num_processes 1 -m mmr.train --config configs/control/mr_replay_8b_outer.yaml --set \
    output_dir=$SMOKE/ckpt training.max_steps=2 training.save_steps=1
  mkdir -p $SMOKE/eval
  for n in nllb-200-3.3B mt_v3_8b_outer-pivot; do
    OUT_DIR=$SMOKE/eval LEVELS=medium TOKENS=4096 MAX_MODEL_LEN=8192 TT_DIR=$SMOKE/tt LIMIT=2 scripts/eval_translate_test.sh \$n
  done
  cat $SMOKE/eval/*/summary.json")
echo "smoke $SM"
if [[ "${1:-}" == "smoke" ]]; then
  exit 0
fi
sub() { sbatch --parsable --dependency=afterok:$SM "$@"; }

G0=$(sub --time=24:00:00 --job-name=gen-deepmath-0 "$SB" python scripts/generate_replay.py \
  --src data/train/MR/deepmath_sources.0.jsonl --out data/train/MR/deepmath_qwen3-8b.0.jsonl --per_bucket 4000)
G1=$(sub --time=24:00:00 --job-name=gen-deepmath-1 "$SB" python scripts/generate_replay.py \
  --src data/train/MR/deepmath_sources.1.jsonl --out data/train/MR/deepmath_qwen3-8b.1.jsonl --per_bucket 4000)
A=$(sub --time=24:00:00 --job-name=ctl-1a-replay "$SB" scripts/run_mt_v3_8b.sh configs/control/mr_replay_8b_outer.yaml)
B=$(sub --time=24:00:00 --dependency=afterok:$SM:$G0:$G1 --job-name=ctl-1b-deepmath "$SB" \
  scripts/run_mt_v3_8b.sh configs/control/mr_deepmath_8b_outer.yaml)
S1=$(sub --time=24:00:00 --job-name=ctl-2b-mt-only "$SB" scripts/run_mt_v3_8b.sh configs/control/mt_only_8b_outer.yaml)
S2=$(sub --time=24:00:00 --dependency=afterok:$SM:$G0:$G1:$S1 --job-name=ctl-2b-mt-then-mr "$SB" \
  scripts/run_mt_v3_8b.sh configs/control/mt_only_then_deepmath_8b_outer.yaml)
T=()
T+=($(sub --time=12:00:00 --job-name=tt-nllb "$SB" bash -c \
  "python scripts/translate_test.py --translator nllb && scripts/eval_translate_test.sh nllb-200-3.3B"))
T+=($(sub --time=12:00:00 --job-name=tt-qwen3-8b "$SB" bash -c \
  "python scripts/translate_test.py --translator qwen --name qwen3-8b && scripts/eval_translate_test.sh qwen3-8b"))
T+=($(sub --time=12:00:00 --job-name=tt-mt3-outer "$SB" bash -c \
  "python scripts/translate_test.py --translator qwen --name mt_v3_8b_outer --model $MT3 && scripts/eval_translate_test.sh mt_v3_8b_outer"))
T+=($(sub --time=12:00:00 --job-name=tt-mt3-pivot "$SB" bash -c \
  "python scripts/translate_test.py --translator qwen --name mt_v3_8b_outer-pivot --pivot --model $MT3 && scripts/eval_translate_test.sh mt_v3_8b_outer-pivot"))
echo "generation $G0 $G1 | 1a $A | 1b $B | 2B stage 1 $S1, stage 2 $S2 | translate-test ${T[*]}"
