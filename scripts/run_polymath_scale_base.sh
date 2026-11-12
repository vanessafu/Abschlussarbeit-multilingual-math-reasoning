#!/usr/bin/env bash
# Qwen3-8B-Base / Qwen3-14B-Base without LoRA on PolyMath low + medium, same setup as the 4B v2 runs
# (scripts/eval_polymath_4b_v2.sh: v7 native / en, en de sw uzn hsb dsb, 2560 / 4096 new tokens), to decide which
# size gets the MT LoRA. Weights: $WORK/mmr/models/<name> (hf download Qwen/<name> --local-dir ...).
#   sbatch --time=08:00:00 --job-name=pm-8b-base  scripts/slurm/run.sbatch scripts/run_polymath_scale_base.sh Qwen3-8B-Base
#   sbatch --time=12:00:00 --job-name=pm-14b-base scripts/slurm/run.sbatch scripts/run_polymath_scale_base.sh Qwen3-14B-Base
# Results: outputs/eval/polymath_v2_scale/<name>__polymath-{low,medium}/ (4B base: outputs/eval/polymath_4b_v2)
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"
OUT_DIR=outputs/eval/polymath_v2_scale scripts/eval_polymath_4b_v2.sh "/home/atuin/b279bb/b279bb39/mmr/models/$NAME"
