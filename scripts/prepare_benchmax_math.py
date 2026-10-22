"""Download the BenchMAX_Math test split (= MGSM, 250 problems) and save it in the same JSONL
format as m-imo: one problem per line, one column per language + one shared answer.
    python scripts/prepare_benchmax_math.py      # -> data/test/benchmax-math/benchmax-math.jsonl

BenchMAX has no Ukrainian, so the `uk` column is missing from this file.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

LANGS = ["en", "de", "zh", "vi"]  # uk is not in BenchMAX

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/test/benchmax-math/benchmax-math.jsonl")
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()

out = Path(args.out)
if out.exists() and not args.overwrite:
    raise SystemExit(f"{out} already exists (maybe hand-edited). Use --overwrite to replace it.")

splits = {lang: load_dataset("LLaMAX/BenchMAX_Math", lang, split="test") for lang in LANGS}
n = len(splits["en"])
assert all(len(ds) == n for ds in splits.values()), {l: len(ds) for l, ds in splits.items()}

rows = []
for i in range(n):
    answers = {lang: splits[lang][i]["answer_number"] for lang in LANGS}
    if len(set(answers.values())) > 1:  # rows are aligned across languages; check it
        raise SystemExit(f"Problem {i}: answers differ across languages: {answers}")
    rows.append({"id": f"benchmax-math-{i}", **{lang: splits[lang][i]["question"] for lang in LANGS},
                 "answer": str(answers["en"])})

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"Saved {len(rows)} problems, languages {LANGS} -> {out}")
