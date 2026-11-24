#!/usr/bin/env bash
# Layer ablation for MT LoRA v3 on Qwen3-8B (36 layers): how many of the bottom (next to the embeddings) and top
# layers get the LoRA adapter. Everything else as configs/train_mt_v3_8b_outer.yaml (data + replay, r 16, lr 1e-4,
# selection by dev chrF++ + dev MR, PolyMath in thinking mode); only lora.layers_to_transform = {bottom: B, top: T}.
#
#   scripts/run_layer_ablation.sh                  # default grid, PolyMath-low only, merged models deleted after eval
#   scripts/run_layer_ablation.sh 9:0 0:9          # own grid: B:T pairs
#   EVAL_LEVELS="low medium" scripts/run_layer_ablation.sh 4:4     # also medium (+~6 h per run)
#   DRY_RUN=1 scripts/run_layer_ablation.sh        # only write the configs, print the sbatch commands
#
# Default grid (with the existing runs: 9:9 = mt_v3_8b_outer, 18:18 = mt_v3_8b_all, not retrained):
#   9:0  0:9     which end matters (half of outer each, same number of parameters)
#   18:0 0:18    one end only, same number of layers as outer (9:9)
#   4:4  13:13   symmetric, fewer / more layers than outer
# Cost per run (one A100): ~9.5 h training + ~1.6 h checkpoint selection + ~1 h PolyMath-low (+ ~6.3 h medium).
# -> configs/ablation/train_mt_v3_8b_b<B>_t<T>.yaml, checkpoints $WORK/mmr/checkpoints/mt_v3_8b_b<B>_t<T>,
#    eval outputs/eval/polymath_thinking/Qwen3-8B-mt_v3_8b_b<B>_t<T>__polymath-<level>;
#    table: python scripts/layer_ablation_results.py
set -euo pipefail
cd "$(dirname "$0")/.."
GRID=("$@")
(( ${#GRID[@]} )) || GRID=(9:0 0:9 18:0 0:18 4:4 13:13)
mkdir -p configs/ablation
for bt in "${GRID[@]}"; do
  B=${bt%%:*}; T=${bt##*:}
  CFG=configs/ablation/train_mt_v3_8b_b${B}_t${T}.yaml
  python - "$B" "$T" "$CFG" <<'EOF'
import sys, yaml
b, t, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cfg = yaml.safe_load(open("configs/train_mt_v3_8b_outer.yaml"))
cfg["output_dir"] = cfg["output_dir"].replace("mt_v3_8b_outer", f"mt_v3_8b_b{b}_t{t}")
cfg["lora"]["layers_to_transform"] = {"bottom": b, "top": t}
head = (f"# Layer ablation (scripts/run_layer_ablation.sh): configs/train_mt_v3_8b_outer.yaml with LoRA on the first {b}\n"
        f"# and the last {t} of the 36 layers. Generated, do not edit: change the outer config and rerun the script.\n")
open(out, "w").write(head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=120))
EOF
  CMD=(sbatch --time=24:00:00 --job-name="abl-b${B}-t${T}" scripts/slurm/run.sbatch
       env EVAL_LEVELS="${EVAL_LEVELS:-low}" DELETE_MERGED="${DELETE_MERGED-1}" scripts/run_mt_v3_8b.sh "$CFG")
  if [[ -n "${DRY_RUN:-}" ]]; then echo "${CMD[*]}"; else "${CMD[@]}"; fi
done
