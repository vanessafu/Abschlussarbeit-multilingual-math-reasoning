"""Download an MCLM subset and save the selected language columns + answer as one JSONL file.
    python scripts/prepare_mclm.py                         # -> data/test/m-imo.jsonl
    python scripts/prepare_mclm.py --subset mt-math100     # other MCLM subsets
"""

import argparse
import json
from pathlib import Path

import pandas as pd

COLUMNS = {"en": "en", "de": "de", "zh-cn": "zh", "uk": "uk", "vi": "vi"}

p = argparse.ArgumentParser()
p.add_argument("--subset", default="m-imo")
p.add_argument("--out", default=None, help="default: data/test/<subset>.jsonl")
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()

out = Path(args.out or f"data/test/{args.subset}.jsonl")
if out.exists() and not args.overwrite:
    raise SystemExit(f"{out} already exists (maybe hand-edited). Use --overwrite to replace it.")

df = pd.read_parquet(f"hf://datasets/amphora/MCLM/{args.subset}.parquet")
df = df[list(COLUMNS) + ["answer"]].rename(columns=COLUMNS)
missing = df.isna().sum()
if missing.any():
    print("WARNING: missing values per column:\n", missing[missing > 0])

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    for i, row in enumerate(df.to_dict(orient="records")):
        f.write(json.dumps({"id": f"{args.subset}-{i}", **row}, ensure_ascii=False) + "\n")
print(f"Saved {len(df)} problems, languages {list(COLUMNS.values())} -> {out}")
