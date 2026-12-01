#!/usr/bin/env bash
# Two LoRA adapters on disjoint layers, trained separately from Qwen3-8B, merged into one model WITHOUT further
# training (layer swapping with LoRA): the reasoning adapter on the middle layers (mr_deepmath_all_8b_inner) + the
# language adapter on the outer layers (mt_v3_8b_outer), then PolyMath low + medium in thinking mode.
# Counterpart of configs/control/mr_inner_then_mt_8b_outer.yaml (stage 2 trained on top of the inner MR model).
#   scripts/eval_adapter_combo.sh <adapter dir 1> <adapter dir 2> <name>
#   e.g. .../mr_deepmath_all_8b_inner/checkpoint-<best> .../mt_v3_8b_outer/checkpoint-1342 Qwen3-8B-combo_mrinner_mtouter
# -> outputs/eval/polymath_thinking/<name>__polymath-{low,medium}/ (the merged model is deleted afterwards)
set -euo pipefail
cd "$(dirname "$0")/.."
A1="$1"; A2="$2"; NAME="$3"
ROOT=/hnvme/workspace/$USER-mmr; [[ -d $ROOT ]] || ROOT=/home/atuin/b279bb/$USER/mmr
BASE=$ROOT/models/Qwen3-8B; OUT=$ROOT/checkpoints/combo/$NAME
mkdir -p "$ROOT/checkpoints/combo"
python - "$BASE" "$A1" "$A2" "$OUT" <<'EOF'
import json, sys
from pathlib import Path
from mmr.train import merge_lora
base, a1, a2, out = sys.argv[1:]
l1, l2 = (set(json.load(open(Path(a) / "adapter_config.json"))["layers_to_transform"] or []) for a in (a1, a2))
assert l1 and l2 and not l1 & l2, f"adapters must be on disjoint layers: {sorted(l1 & l2)}"
tmp = out + ".stage1"
merge_lora(base, a1, tmp)   # base + adapter 1
merge_lora(tmp, a2, out)    # + adapter 2 (its delta was learned on the base model; disjoint layers -> no overlap)
import shutil; shutil.rmtree(tmp)
Path(out, "selected_checkpoint.txt").write_text(f"{a1} + {a2}\n")
print(f"merged {sorted(l1)} + {sorted(l2)} -> {out}")
EOF
LEVELS="low medium" scripts/eval_polymath_thinking.sh "$OUT"
rm -rf "${OUT:?}"
