"""Math-reasoning (MR) data for MT LoRA v3 (Qwen3-8B, thinking mode): dev set for checkpoint selection and the
source problems for the self-distilled replay (scripts/generate_replay.py).

    python scripts/prepare_mr_data.py
    -> data/dev/MR/mgsm_dev.jsonl           MGSM problems 125-249 (the half that is NOT PolyMath-low = MGSM 0-124),
                                           {"id", "en", "de", "sw", "uzn", "answer"} (uzn = the localized MGSM uzn);
                                           no hsb / dsb (they exist only for the PolyMath test problems)
    -> data/train/MR/replay_sources.jsonl  {"id", "lang", "source", "level", "question", "answer"}: lang en or de
                                           (de: question still English here, translated by generate_replay.py);
                                           GSM8K train (openai/gsm8k) + MATH train (EleutherAI/hendrycks_math,
                                           levels 2-5), en and de rows are disjoint problems

Decontamination: problems sharing a word 13-gram with PolyMath low / medium (en) or MGSM (en, all 250) are dropped.
GSM8K train vs MGSM (= GSM8K test) are disjoint by construction.
"""
import argparse
import random
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from mmr.utils import read_jsonl, write_jsonl

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus"]


def words(s: str) -> list[str]:
    return re.sub(r"[^\w]+", " ", s.lower()).split()


def ngrams(s: str, n: int = 13) -> set[tuple]:
    w = words(s)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def last_boxed(s: str) -> str | None:
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k].strip()
    return None


p = argparse.ArgumentParser()
p.add_argument("--n_gsm8k", type=int, default=2200, help="candidates per language (more than kept: not all solved)")
p.add_argument("--n_math", type=int, default=2200)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

# ---- dev MR
mgsm = read_jsonl("data/test/mgsm/mgsm.jsonl")
pm_low = read_jsonl("data/test/polymath/low.jsonl")
assert all(m["en"].strip() == pl["en"].strip() for m, pl in zip(mgsm[:125], pm_low)), "PolyMath-low != MGSM 0-124"
dev = [{"id": f"mgsm-dev-{i}", **{k: m[k] for k in ["en", "de", "sw", "uzn"]}, "answer": m["answer"]}
       for i, m in enumerate(mgsm[125:], start=125)]
assert not {m["en"] for m in mgsm[125:]} & {pl["en"] for pl in pm_low}
write_jsonl(dev, "data/dev/MR/mgsm_dev.jsonl")
print(f"dev MR: {len(dev)} problems -> data/dev/MR/mgsm_dev.jsonl")

# ---- replay sources
test_ngrams = set()
for f in ["data/test/polymath/low.jsonl", "data/test/polymath/medium.jsonl", "data/test/mgsm/mgsm.jsonl"]:
    for r in read_jsonl(f):
        test_ngrams |= ngrams(r["en"])

gsm = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
gsm_rows = [{"source": "gsm8k", "level": None, "question": q.strip(), "answer": a.split("####")[-1].strip().replace(",", "")}
            for q, a in zip(gsm["question"], gsm["answer"])]
math_rows = []
for subj in MATH_SUBJECTS:
    df = pd.read_parquet(hf_hub_download("EleutherAI/hendrycks_math", f"{subj}/train-00000-of-00001.parquet",
                                         repo_type="dataset"))
    for prob, sol, level in zip(df["problem"], df["solution"], df["level"]):
        ans = last_boxed(sol)
        lv = int(level.split()[-1]) if level.split()[-1].isdigit() else None
        if ans and lv and lv >= 2:
            math_rows.append({"source": f"math/{subj}", "level": lv, "question": prob.strip(), "answer": ans})

out, dropped = [], 0
rng = random.Random(args.seed)
for name, rows, n in [("gsm8k", gsm_rows, args.n_gsm8k), ("math", math_rows, args.n_math)]:
    clean = [r for r in rows if not (ngrams(r["question"]) & test_ngrams)]
    dropped += len(rows) - len(clean)
    picked = rng.sample(clean, 2 * n)  # first half en, second half de: disjoint problems
    for lang, part in [("en", picked[:n]), ("de", picked[n:])]:
        out += [{"id": f"{name}-{lang}-{i}", "lang": lang, **r} for i, r in enumerate(part)]
write_jsonl(out, "data/train/MR/replay_sources.jsonl")
print(f"replay sources: {len(out)} rows ({dropped} contaminated dropped; GSM8K {len(gsm_rows)}, MATH lv2-5 "
      f"{len(math_rows)}) -> data/train/MR/replay_sources.jsonl")
