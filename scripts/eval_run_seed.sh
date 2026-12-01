#!/usr/bin/env bash
# One sampling seed of PolyMath (thinking mode, scripts/eval_polymath_thinking.sh) for a trained run, by run name.
# Uses the merged model <ws>/checkpoints/<run>/Qwen3-8B-<run> if it exists; otherwise merges the selected adapter
# (dev_scores.json "best", copied to the workspace) into a per-seed temporary dir with the SAME basename (so the eval
# dir name is the usual one and several seeds can run in parallel) and deletes it afterwards.
#   scripts/eval_run_seed.sh <run|Qwen3-8B> <seed> [levels, default "low medium"]
#   e.g. sbatch --time=09:00:00 --job-name=s43-b13 scripts/slurm/run_helma.sbatch scripts/eval_run_seed.sh mt_v3_8b_b13_t13 43
# -> outputs/eval/polymath_thinking/Qwen3-8B-<run>__polymath-<level>__seed<seed>/; tables: scripts/seed_results.py
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="$1"; SEED="$2"; LEVELS="${3:-low medium}"
ROOT=/hnvme/workspace/$USER-mmr; [[ -d $ROOT ]] || ROOT=/home/atuin/b279bb/$USER/mmr
if [[ "$RUN" == Qwen3-8B ]]; then
  SEED=$SEED LEVELS="$LEVELS" scripts/eval_polymath_thinking.sh "$ROOT/models/Qwen3-8B"
  exit 0
fi
DIR=$ROOT/checkpoints/$RUN; MERGED=$DIR/Qwen3-8B-$RUN
TMP=""
if [[ ! -f $MERGED/config.json ]]; then
  BEST=$(python -c "import json; print(json.load(open('$DIR/dev_scores.json'))['best'])")
  TMP=$DIR/tmp_seed$SEED; MERGED=$TMP/Qwen3-8B-$RUN
  rm -rf "$TMP"; mkdir -p "$TMP"
  python -c "from mmr.train import merge_lora; merge_lora('$ROOT/models/Qwen3-8B', '$DIR/checkpoint-$BEST', '$MERGED')"
fi
echo ">>> $RUN seed $SEED: $MERGED | $LEVELS"
SEED=$SEED LEVELS="$LEVELS" scripts/eval_polymath_thinking.sh "$MERGED"
[[ -n "$TMP" ]] && rm -rf "${TMP:?}"
exit 0
