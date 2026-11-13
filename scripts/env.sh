# Cluster environment for FAU NHR Alex. Source it (login node, interactive job, or sbatch script):
#   source scripts/env.sh

module purge
module load uv/0.11.4
# nvcc for JIT kernels (vLLM's flashinfer sampler); must match torch's CUDA (13.0). Sets CUDA_HOME.
module load cuda/13.0.2

export MMR_SW_ROOT="${MMR_SW_ROOT:-$HOME/mmr-env}"
export MMR_DATA_ROOT="${MMR_DATA_ROOT:-$WORK/mmr}"
export MMR_VENV="$MMR_SW_ROOT/venv"
# models downloaded with `hf download <id> --local-dir $MMR_MODEL_ROOT/<name>`, on $WORK (few large files: the
# group limit on $WORK is the inode count, not the size; $HOME has only ~105 GB). Moved from $HOME/mmr-models 2026-11-13.
export MMR_MODEL_ROOT="${MMR_MODEL_ROOT:-$WORK/mmr/models}"

# uv: cache on the same filesystem as the venv
export UV_CACHE_DIR="$MMR_SW_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$MMR_SW_ROOT/python"
export UV_PROJECT_ENVIRONMENT="$MMR_VENV"
export PIP_CACHE_DIR="$MMR_SW_ROOT/cache/pip"

#model weights / datasets / compile caches on $WORK 
export HF_HOME="$MMR_DATA_ROOT/cache/huggingface"   # hub + datasets
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"   # token (+ stored_tokens) in $HOME, not $WORK
# small compile caches in $HOME: the group inode quota on $WORK (atuin) is exceeded, so no new files there
export TORCH_HOME="$MMR_SW_ROOT/cache/torch"
export TRITON_CACHE_DIR="$MMR_SW_ROOT/cache/triton"
export VLLM_CACHE_ROOT="$MMR_SW_ROOT/cache/vllm"
export FLASHINFER_WORKSPACE_BASE="$MMR_SW_ROOT/cache"   # JIT kernels -> $MMR_SW_ROOT/cache/.cache/flashinfer
export XDG_CACHE_HOME="$MMR_SW_ROOT/cache/xdg"    # catch-all for libraries that use ~/.cache
export WANDB_DIR="$MMR_DATA_ROOT/wandb"

# Compute nodes have no direct internet access; downloads go through the NHR proxy.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export http_proxy=http://proxy.nhr.fau.de:80
  export https_proxy=http://proxy.nhr.fau.de:80
fi

mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME" "$(dirname "$HF_TOKEN_PATH")" "$TORCH_HOME" "$TRITON_CACHE_DIR" \
         "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" "$WANDB_DIR"

if [[ -f "$MMR_VENV/bin/activate" ]]; then
  source "$MMR_VENV/bin/activate"
else
  echo "env.sh: no venv at $MMR_VENV yet -- run scripts/setup_env.sh on the login node" >&2
fi
