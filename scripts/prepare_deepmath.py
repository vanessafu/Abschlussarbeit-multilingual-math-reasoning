"""English-only math-reasoning sources from DeepMath-103K (zwhe99/DeepMath-103K) for the MR-only control runs
(configs/control/, scripts/run_controls.sh): Qwen3-8B solves them itself in thinking mode (scripts/generate_replay.py,
as the v3 replay), only its correct, complete solutions are trained on. The R1 solutions of the dataset are NOT used
(off-policy for Qwen3-8B).

    hf download zwhe99/DeepMath-103K --repo-type dataset --local-dir $WORK/mmr/raw/DeepMath-103K   # login node
    python scripts/prepare_deepmath.py
    -> data/train/MR/deepmath_sources.<k>.jsonl   {"id", "lang": "en", "source": "deepmath/<topic>", "level": difficulty,
                                                  "question", "answer"}, --shards files (one generation job each)

Larger MR-only runs (configs/control/mr_deepmath_all_8b_*.yaml): the rest of the pool,
    python scripts/prepare_deepmath.py --n 1000000 --exclude data/train/MR/deepmath_sources.{0,1}.jsonl \
        --shard_size 8000 --out data/train/MR/deepmath_sources_ext

A random --n problems (seed 0) out of all difficulties; dropped first: difficulty < 0, questions over --max_chars,
and problems sharing a word 13-gram with PolyMath low / medium (en) or MGSM (en, all 250; dev MR = MGSM 125-249),
as scripts/prepare_mr_data.py. Not all are kept after generation (wrong / truncated / > 6000 tokens): --n is the
number of candidates, the kept rows are capped by generate_replay.py --per_bucket.
"""
import argparse
import glob
import os
import random
import re

import pandas as pd

from mmr.utils import read_jsonl, write_jsonl


def ngrams(s: str, n: int = 13) -> set[tuple]:
    w = re.sub(r"[^\w]+", " ", s.lower()).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


p = argparse.ArgumentParser()
p.add_argument("--raw", default=f"{os.environ.get('WORK', '')}/mmr/raw/DeepMath-103K/data")
p.add_argument("--n", type=int, default=16000)
p.add_argument("--shards", type=int, default=2)
p.add_argument("--max_chars", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="data/train/MR/deepmath_sources")
p.add_argument("--exclude", nargs="*", default=[], help="source files whose problems are not drawn again (by id)")
p.add_argument("--shard_size", type=int, help="instead of --shards: shards of this many problems")
args = p.parse_args()

df = pd.concat(pd.read_parquet(f, columns=["question", "final_answer", "difficulty", "topic"])
               for f in sorted(glob.glob(f"{args.raw}/*.parquet"))).reset_index(drop=True)
print(f"DeepMath-103K: {len(df)} problems")
test = set()
for f in ["data/test/polymath/low.jsonl", "data/test/polymath/medium.jsonl", "data/test/mgsm/mgsm.jsonl"]:
    for r in read_jsonl(f):
        test |= ngrams(r["en"])
rows, drops = [], {"difficulty": 0, "long": 0, "no answer": 0, "13-gram overlap": 0}
for i, r in df.iterrows():
    q, a = r["question"].strip(), str(r["final_answer"]).strip()
    if r["difficulty"] < 0:
        drops["difficulty"] += 1
    elif len(q) > args.max_chars:
        drops["long"] += 1
    elif not a:
        drops["no answer"] += 1
    elif ngrams(q) & test:
        drops["13-gram overlap"] += 1
    else:
        topic = r["topic"].split(" -> ")[1] if " -> " in r["topic"] else r["topic"]
        rows.append({"id": f"deepmath-{i}", "lang": "en", "source": f"deepmath/{topic}", "level": float(r["difficulty"]),
                     "question": q, "answer": a})
print(f"dropped: {drops}; {len(rows)} candidates")
if args.exclude:
    used = {r["id"] for f in args.exclude for r in read_jsonl(f)}
    rows = [r for r in rows if r["id"] not in used]
    print(f"excluded {len(used)} already drawn problems -> {len(rows)} left")
rows = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
if args.shard_size:
    args.shards = -(-len(rows) // args.shard_size)
for k in range(args.shards):
    shard = rows[k::args.shards]
    write_jsonl(shard, f"{args.out}.{k}.jsonl")
    print(f"-> {args.out}.{k}.jsonl: {len(shard)} problems")
print("difficulty:", pd.Series([r["level"] for r in rows]).value_counts().sort_index().to_dict())
