"""MT training set v1: --n pairs per language from the cleaned data (scripts/clean_mt.py), best sources first.

    python scripts/build_mt_train.py               # -> data/train/MT/v1/{lang}.jsonl + README.md
    python scripts/build_mt_train.py --n 30000

Selection per language:
  1. all human-translated pairs (SMOL documents, SMOL sentences, MAFAND train; hau / swh only)
  2. the rest from NLLB, best first: LaBSE cosine (laser_score if LaBSE was skipped). Hausa: sentences with a hooked
     letter (ɓ ɗ ƙ ƴ, after HausaHooks restoration) first, then the others, so the training data follows the standard
     orthography as far as the data allows.
Row: {"id", "src", "tgt", "origin"[, "doc": true]}. A SMOL document counts as one row. mmr.train builds the 5-shot
prompts; demonstrations come from sentence rows only.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from mmr.utils import read_jsonl, write_jsonl

HOOKS = "ɓɗƙƴƁƊƘƳ"
TRUSTED = ["smoldoc", "smolsent", "mafand"]

p = argparse.ArgumentParser()
p.add_argument("--dir", default="data/train/MT/v1")
p.add_argument("--langs", nargs="+", default=["hau_Latn", "swh_Latn", "uzn_Latn"])
p.add_argument("--n", type=int, default=40000)
args = p.parse_args()
d = Path(args.dir)

report = ["# MT training set v1\n",
          f"Built by scripts/build_mt_train.py from {{lang}}.clean.jsonl (scripts/clean_mt.py, see clean_report.md), "
          f"{args.n} rows per language: all human-translated pairs, then NLLB by LaBSE cosine (Hausa: hooked "
          "sentences first).\n",
          "| lang | " + " | ".join(TRUSTED + ["nllb"]) + " | total | available NLLB | lowest NLLB LaBSE | "
          "hooked (hau) | mean words (src) |", "|---" * (len(TRUSTED) + 7) + "|"]
for lang in args.langs:
    clean = read_jsonl(d / f"{lang}.clean.jsonl")
    trusted = [r for o in TRUSTED for r in clean if r["origin"] == o][: args.n]
    nllb = [r for r in clean if r["origin"] == "nllb"]
    score = "labse" if nllb and "labse" in nllb[0] else "laser_score"
    hooked = (lambda r: any(c in r["src"] for c in HOOKS)) if lang == "hau_Latn" else (lambda r: True)
    nllb.sort(key=lambda r: (not hooked(r), -r[score]))
    picked = nllb[: args.n - len(trusted)]
    rows = [{"id": r.get("id") or f"nllb-{lang}-{i}", "src": r["src"], "tgt": r["tgt"], "origin": r["origin"],
             **({"doc": True} if r.get("doc") else {})} for i, r in enumerate(trusted + picked)]
    write_jsonl(rows, d / f"{lang}.jsonl")
    counts = Counter(r["origin"] for r in rows)
    hook_share = f"{sum(any(c in r['src'] for c in HOOKS) for r in rows) / len(rows):.1%}" if lang == "hau_Latn" else "-"
    low = f"{min(r[score] for r in picked):.3f} ({score})" if picked else "-"
    report.append(f"| {lang} | " + " | ".join(str(counts[o]) for o in TRUSTED + ["nllb"])
                  + f" | {len(rows)} | {len(nllb)} | {low} | {hook_share} | "
                  f"{sum(len(r['src'].split()) for r in rows) / len(rows):.1f} |")
    if len(rows) < args.n:
        report.append(f"\n**{lang}: only {len(rows)} rows available (< {args.n}).**\n")

(d / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print("\n".join(report))
print(json.dumps({lang: str(d / f"{lang}.jsonl") for lang in args.langs}))
