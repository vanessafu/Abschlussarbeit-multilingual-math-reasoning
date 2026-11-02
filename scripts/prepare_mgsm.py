"""Download MGSM (en, de, sw: juletxara/mgsm) and AfriMGSM (ha: masakhane/afrimgsm) and save one
file per language and split:
    python scripts/prepare_mgsm.py
    -> data/test/mgsm/{lang}.jsonl          test split, 250 problems (baseline eval)
    -> data/test/mgsm/{lang}.fewshot.jsonl  train split, 8 problems with CoT (few-shot demos)
    -> data/test/mgsm/mgsm.jsonl            test split, one column per language (eval format, as m-imo)

Rows are aligned by position across languages (same problem = same id). The texts are saved
as published; e.g. train questions keep their "Question: " / "Frage: " prefixes, which the
Hausa train split does not have. Then: scripts/fix_mgsm_ha.py, scripts/check_mgsm.py, and
    python scripts/prepare_mgsm.py --combine   # rebuild mgsm.jsonl from the (fixed) per-language files

Uzbek (uzn) is not on the Hub: data/test/mgsm/uzn.jsonl / uzn.fewshot.jsonl are added by hand (localized
translation with question_en / localization fields) and are only read by --combine.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

SOURCES = {  # our language code -> (HF repo, config)
    "en": ("juletxara/mgsm", "en"),
    "de": ("juletxara/mgsm", "de"),
    "sw": ("juletxara/mgsm", "sw"),
    "ha": ("masakhane/afrimgsm", "hau"),
}
LOCAL = ["uzn"]  # per-language files added by hand, combined but not downloaded


def fmt_number(x):
    return str(int(x)) if float(x).is_integer() else str(x)


p = argparse.ArgumentParser()
p.add_argument("--out", default="data/test/mgsm")
p.add_argument("--langs", nargs="+", default=list(SOURCES))
p.add_argument("--overwrite", action="store_true")
p.add_argument("--combine", action="store_true", help="only rebuild mgsm.jsonl from the per-language files")
args = p.parse_args()

out = Path(args.out)


def combine():
    per_lang = {}
    for lang in args.langs + [l for l in LOCAL if l not in args.langs]:
        with open(out / f"{lang}.jsonl", encoding="utf-8") as f:
            per_lang[lang] = [json.loads(line) for line in f]
    rows = []
    for parallel in zip(*per_lang.values(), strict=True):
        assert len({(r["id"], r["answer"]) for r in parallel}) == 1, parallel
        rows.append({"id": parallel[0]["id"], **{lang: r["question"] for lang, r in zip(per_lang, parallel)},
                     "answer": parallel[0]["answer"]})
    with open(out / "mgsm.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} problems, languages {list(per_lang)} -> {out / 'mgsm.jsonl'}")


if args.combine:
    combine()
    raise SystemExit
out.mkdir(parents=True, exist_ok=True)
data = {lang: load_dataset(*SOURCES[lang]) for lang in args.langs}

for split, suffix, prefix in [("test", "", "mgsm"), ("train", ".fewshot", "mgsm-train")]:
    n = len(data["en"][split])
    for lang, ds in data.items():
        assert len(ds[split]) == n, f"{lang} {split}: {len(ds[split])} rows vs {n} in en"
    for i in range(n):  # rows are aligned across languages; check it via the answers
        answers = {lang: ds[split][i]["answer_number"] for lang, ds in data.items()}
        if len(set(answers.values())) > 1:
            raise SystemExit(f"{split} problem {i}: answers differ across languages: {answers}")

    for lang, ds in data.items():
        path = out / f"{lang}{suffix}.jsonl"
        if path.exists() and not args.overwrite:
            raise SystemExit(f"{path} already exists (maybe hand-edited). Use --overwrite to replace it.")
        with open(path, "w", encoding="utf-8") as f:
            for i, row in enumerate(ds[split]):
                rec = {"id": f"{prefix}-{i}", "question": row["question"], "answer": fmt_number(row["answer_number"])}
                if split == "train":
                    rec |= {"cot": row["answer"], "equation_solution": row["equation_solution"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{split:5s} {lang}: {len(ds[split])} -> {path}")

combine()
