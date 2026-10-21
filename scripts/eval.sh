#!/usr/bin/env bash
# Usage: scripts/eval.sh configs/eval_baseline.yaml [--set key=value ...]
set -euo pipefail
cd "$(dirname "$0")/.."
python -m mmr.evaluate --config "$@"
