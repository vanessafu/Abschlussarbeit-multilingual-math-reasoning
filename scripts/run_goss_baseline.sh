#!/usr/bin/env bash
# gpt-oss-20b without LoRA (MXFP4 as released): PolyMath low + medium as the MT LoRA models (scripts/run_goss.sh).
# dev chrF++ of the base model = step 0 of each LoRA run (scripts/goss_dev_chrf.py).
#   sbatch --time=04:00:00 --job-name=goss-base scripts/slurm/run.sbatch scripts/run_goss_baseline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/eval_polymath_goss.sh /home/atuin/b279bb/b279bb39/mmr/models/gpt-oss-20b gpt-oss-20b
python scripts/goss_results.py
