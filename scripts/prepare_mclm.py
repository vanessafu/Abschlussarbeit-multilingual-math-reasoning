"""Download an MCLM subset and save the selected language columns + answer as one JSONL file.
    python scripts/prepare_mclm.py                         # -> data/test/m-imo.jsonl
    python scripts/prepare_mclm.py --subset MT-AIME2024    # -> data/test/mt-aime2024.jsonl
    python scripts/prepare_mclm.py --subset MT-MATH100     # other MCLM subsets (config names)
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

COLUMNS = {"en": "en", "de": "de", "zh-cn": "zh", "uk": "uk", "vi": "vi"}

p = argparse.ArgumentParser()
p.add_argument("--subset", default="M-IMO", choices=["M-IMO", "MT-MATH100", "MT-AIME2024"])
p.add_argument("--out", default=None, help="default: data/test/<subset lowercased>.jsonl")
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()

name = args.subset.lower()
out = Path(args.out or f"data/test/{name}.jsonl")
if out.exists() and not args.overwrite:
    raise SystemExit(f"{out} already exists (maybe hand-edited). Use --overwrite to replace it.")

# Login using e.g. `huggingface-cli login` to access this dataset
df = load_dataset("amphora/MCLM", args.subset, split="test").to_pandas()
df = df[list(COLUMNS) + ["answer"]].rename(columns=COLUMNS)
missing = df.isna().sum()
if missing.any():
    print("WARNING: missing values per column:\n", missing[missing > 0])
df["answer"] = df["answer"].astype(str)  # MT-AIME2024 stores ints

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    for i, row in enumerate(df.to_dict(orient="records")):
        f.write(json.dumps({"id": f"{name}-{i}", **row}, ensure_ascii=False) + "\n")
print(f"Saved {len(df)} problems, languages {list(COLUMNS.values())} -> {out}")
