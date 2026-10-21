#!/usr/bin/env bash
# Usage: scripts/train_mt.sh configs/train_mt_vi-zh.yaml [--set key=value ...]
set -euo pipefail
cd "$(dirname "$0")/.."
accelerate launch -m mmr.train --config "$@"
