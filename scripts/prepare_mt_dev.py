"""MT dev set v1 (checkpoint selection): FLORES+ dev, X -> English, deduplicated against FLORES+ devtest (test).

    python scripts/prepare_mt_dev.py
    -> data/dev/MT/flores_v1/{hau_Latn,swh_Latn,uzn_Latn}.jsonl   {"id", "src", "tgt"}, aligned across languages
    -> data/dev/MT/flores_v1/overlap_report.md

Training data is decontaminated against this dev set, devtest and the math test sets by scripts/clean_mt.py.

The dev set is scored like the devtest chrF++ eval (scripts/flores_coverage.py): its first 5 rows are the 5-shot
demonstrations, the rest is scored. Overlap = the source or the English side matches a sentence of the other set
exactly (after normalizing: NFKC, lowercase, punctuation and whitespace removed) or nearly (character 5-gram
Jaccard >= --near). A dev id that overlaps devtest in any language is dropped for all languages.
"""

import argparse
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from mmr.utils import read_jsonl, write_jsonl

N = 5  # character n-gram size for near duplicates


def norm(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def grams(text):
    t = norm(text)
    return {t[i:i + N] for i in range(max(1, len(t) - N + 1))}


class Index:
    """Exact and near-duplicate lookup of query sentences in a reference set."""

    def __init__(self, texts):
        self.exact = {norm(t) for t in texts}
        self.grams = [grams(t) for t in texts]
        self.postings = defaultdict(list)
        for j, g in enumerate(self.grams):
            for x in g:
                self.postings[x].append(j)

    def match(self, text, near):
        """"exact", "near" or None."""
        if norm(text) in self.exact:
            return "exact"
        g = grams(text)
        shared = Counter(j for x in g for j in self.postings.get(x, ()))
        if any(c / (len(g) + len(self.grams[j]) - c) >= near for j, c in shared.items()):
            return "near"
        return None


def flores(split, lang):
    return read_jsonl(Path("data/flores_plus") / split / f"{lang}.jsonl")


p = argparse.ArgumentParser()
p.add_argument("--langs", nargs="+", default=["hau_Latn", "swh_Latn", "uzn_Latn"])
p.add_argument("--out", default="data/dev/MT/flores_v1")
p.add_argument("--near", type=float, default=0.8)
args = p.parse_args()

report = []
dev_en = flores("dev", "eng_Latn")
ids = [r["id"] for r in dev_en]
sides = {"eng_Latn": dev_en} | {lang: flores("dev", lang) for lang in args.langs}
drop, reasons = set(), Counter()
for lang, rows in sides.items():
    assert [r["id"] for r in rows] == ids, f"{lang} dev is not aligned with eng_Latn"
    idx = Index([r["text"] for r in flores("devtest", lang)])
    dup_within = len(rows) - len({norm(r["text"]) for r in rows})
    for r in rows:
        m = idx.match(r["text"], args.near)
        if m:
            drop.add(r["id"])
            reasons[(lang, m)] += 1
    report.append(f"| {lang} | {len(rows)} | {reasons[(lang, 'exact')]} | {reasons[(lang, 'near')]} | {dup_within} |")
report = (["# MT dev v1: FLORES+ dev vs. devtest\n",
           f"Near duplicate: character {N}-gram Jaccard >= {args.near}.\n",
           "| lang | dev sentences | exact in devtest | near in devtest | duplicates within dev |",
           "|---|---|---|---|---|"] + report
          + [f"\nDropped ids (any language overlaps devtest): {sorted(drop) or 'none'}"])
for lang in args.langs:
    rows = [{"id": f"flores-dev-{s['id']}", "src": s["text"], "tgt": e["text"]}
            for s, e in zip(sides[lang], dev_en) if s["id"] not in drop]
    write_jsonl(rows, Path(args.out) / f"{lang}.jsonl")
    report.append(f"{lang}: {len(rows)} pairs (5 demonstrations + {len(rows) - 5} scored)")
out = Path(args.out)
(out / "overlap_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print("\n".join(report))
