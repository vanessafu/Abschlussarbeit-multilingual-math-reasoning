#!/usr/bin/env bash
# PolyMath-medium for the layer-ablation runs (scripts/run_layer_ablation.sh ran low only and deleted the merged
# models). On Helma: the selected adapter (checkpoint-<best> of dev_scores.json, unchanged selection) is copied from
# atuin to the workspace beforehand (compute nodes do not see /home/atuin), merged into Qwen3-8B, evaluated
# (scripts/eval_polymath_thinking.sh, LEVELS=medium), then the merged model (~16 GB) is deleted again.
#   scripts/eval_ablation_medium.sh mt_v3_8b_b4_t4
#   for r in b4_t4 b0_t9 b9_t0 b0_t18 b18_t0 b13_t13; do
#     sbatch --time=12:00:00 --job-name=abl-med-$r scripts/slurm/run_helma.sbatch scripts/eval_ablation_medium.sh mt_v3_8b_$r
#   done
# -> outputs/eval/polymath_thinking/Qwen3-8B-mt_v3_8b_<variant>__polymath-medium/; table: python scripts/layer_ablation_results.py
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="$1"
ROOT=/hnvme/workspace/$USER-mmr; [[ -d $ROOT ]] || ROOT=/home/atuin/b279bb/$USER/mmr
BASE=$ROOT/models/Qwen3-8B; DIR=$ROOT/checkpoints/$RUN
BEST=$(python -c "import json; print(json.load(open('$DIR/dev_scores.json'))['best'])")
MERGED=$DIR/Qwen3-8B-$RUN   # same name as select_checkpoint_mt_mr.py -> same eval dir name as the low runs
echo ">>> $RUN: checkpoint-$BEST -> $MERGED"
[[ -f $MERGED/config.json ]] || python -c "from mmr.train import merge_lora; merge_lora('$BASE', '$DIR/checkpoint-$BEST', '$MERGED')"
cp "$DIR/selected_checkpoint.txt" "$MERGED/"
LEVELS=medium scripts/eval_polymath_thinking.sh "$MERGED"
rm -rf "${MERGED:?}"
