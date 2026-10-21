#!/usr/bin/env bash
# One-time setup on the Alex login node (it has internet; compute nodes only via proxy):
#   scripts/setup_env.sh                 # venv with all extras
#   EXTRAS=vllm,dev scripts/setup_env.sh # subset of extras
# Re-running is safe: it reuses the venv and only installs what changed.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
EXTRAS="${EXTRAS:-vllm,train,dev}"

mkdir -p outputs/slurm   # sbatch --output dir must exist before submitting
[[ -d "$MMR_VENV" ]] || uv venv --python "$PYTHON_VERSION" "$MMR_VENV"
source "$MMR_VENV/bin/activate"
uv pip install -e ".[$EXTRAS]"

python - <<'EOF'
import sys, torch, transformers
print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "| built for CUDA", torch.version.cuda)
print("transformers", transformers.__version__)
try:
    import vllm; print("vllm        ", vllm.__version__)
except ImportError:
    print("vllm         not installed")
EOF
echo "venv: $MMR_VENV  (GPU check happens inside a job: sbatch scripts/slurm/run.sbatch python -c 'import torch; print(torch.cuda.get_device_name())')"
