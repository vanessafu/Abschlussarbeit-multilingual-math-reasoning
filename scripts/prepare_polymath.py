"""Combine data/polymath/<level>/<lang>/data.jsonl (scripts/download_polymath.py) into the eval format, one
column per language (as data/test/mgsm/mgsm.jsonl):

    python scripts/prepare_polymath.py
    -> data/test/polymath/{low,medium}.jsonl    {"id", "en", "de", "sw", "uzn", "hsb", "dsb"[, "ha"], "answer"}

uzn = PluraMath "uz" (Latin script, direct translation; not the localized MGSM uzn).
hsb / dsb = Upper / Lower Sorbian (data/polymath/<level>/{hsb,dsb}/data.jsonl, same ids and answers as en).
ha: neither PolyMath nor PluraMath has Hausa. PolyMath-low = the first 125 MGSM problems (same en / de / sw text),
so for low the Hausa question is taken from data/test/mgsm/mgsm.jsonl (AfriMGSM, fixed by scripts/fix_mgsm_ha.py),
matched on the English question. Rows are aligned by position across languages (checked via the PolyMath ids).
"""
import argparse
import json
import re
from pathlib import Path

from mmr.utils import read_jsonl, write_jsonl

LANGS = {"en": "en", "de": "de", "sw": "sw", "uzn": "uz", "hsb": "hsb", "dsb": "dsb"}  # our code -> PolyMath / PluraMath code


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).strip().lower()


p = argparse.ArgumentParser()
p.add_argument("--src", default="data/polymath")
p.add_argument("--mgsm", default="data/test/mgsm/mgsm.jsonl")
p.add_argument("--out", default="data/test/polymath")
args = p.parse_args()

mgsm = {norm(r["en"]): r for r in read_jsonl(args.mgsm)}
for level in ["low", "medium"]:
    data = {ours: read_jsonl(Path(args.src) / level / theirs / "data.jsonl") for ours, theirs in LANGS.items()}
    rows = []
    for i, en in enumerate(data["en"]):
        row = {"id": f"polymath-{level}-{i}"}
        for ours, theirs in LANGS.items():
            ex = data[ours][i]
            assert ex["id"] == f"{level}-{theirs}-{i}" and ex["answer"] == en["answer"], (level, ours, i)
            row[ours] = ex["question"]
        if level == "low":
            m = mgsm[norm(en["question"])]  # KeyError = not an MGSM problem
            assert str(m["answer"]) == str(en["answer"]), i
            row["ha"] = m["ha"]
        row["answer"] = en["answer"]
        rows.append(row)
    path = Path(args.out) / f"{level}.jsonl"
    write_jsonl(rows, path)
    print(f"{level:8s} {len(rows)} problems, {[k for k in rows[0] if k not in ('id', 'answer')]} -> {path}")
