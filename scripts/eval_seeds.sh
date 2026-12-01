#!/usr/bin/env bash
# Multi-seed PolyMath eval (thinking mode, scripts/eval_polymath_thinking.sh): the same model, other sampling seeds,
# so that per-language accuracies are means over 4 samples per problem (seed 42 = the existing run) instead of one
# (125 problems x 1 sample: 95% CI ~ +-7 pp).
#   scripts/eval_seeds.sh <merged model dir> [seeds, default "43 44 45"]      (LEVELS=low default)
#   sbatch --time=12:00:00 --job-name=seeds-v3 scripts/slurm/run_helma.sbatch scripts/eval_seeds.sh <model>
# -> outputs/eval/polymath_thinking/<basename>__polymath-<level>__seed<s>/; tables: python scripts/seed_results.py
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; SEEDS="${2:-43 44 45}"
for s in $SEEDS; do
  SEED=$s LEVELS="${LEVELS:-low}" scripts/eval_polymath_thinking.sh "$MODEL"
done
