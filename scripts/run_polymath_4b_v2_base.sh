#!/usr/bin/env bash
# Qwen3-4B-Base without LoRA on PolyMath low + medium, as the v2 MT models (scripts/run_mt_v2_4b.sh).
#   sbatch --time=03:00:00 --job-name=pm-4b-v2-base scripts/slurm/run.sbatch scripts/run_polymath_4b_v2_base.sh
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/eval_polymath_4b_v2.sh "$MMR_MODEL_ROOT/Qwen3-4B-Base"
python scripts/polymath_results.py --preset 4b_v2
python scripts/polymath_results.py --preset 4b_v2 --metric math_verify_robust
