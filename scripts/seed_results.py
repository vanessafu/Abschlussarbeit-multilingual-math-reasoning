"""Multi-seed PolyMath results (scripts/eval_seeds.sh): per model and language the accuracy averaged over the seeds
(42 = the original run, + every __seed<s> run found), the spread over seeds, and the paired difference to Qwen3-8B on
the per-problem mean correctness (paired over the 125 problems, 95% CI; * = CI excludes 0). Only seeds that exist
for both the model and Qwen3-8B are used, so every comparison is over the same samples.

    python scripts/seed_results.py [--level low]   -> outputs/eval/polymath_thinking/seed_results_<level>.md
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from mmr.mt_results import load_correct, paired_delta

ROOT = Path("outputs/eval/polymath_thinking")
METRIC = "acc_math_verify_robust"
LANGS = ["en", "de", "sw", "uzn", "hsb", "dsb"]
VERSIONS = {"native": "c1-native_cot_boxed", "en": "c1-en_cot_boxed"}
MODELS = {  # label -> eval dir name (without __polymath-<level>)
    "Qwen3-8B": "Qwen3-8B",
    "v3 outer (MT + replay)": "Qwen3-8B-mt_v3_8b_outer",
    "2B stage 1: MT only": "Qwen3-8B-mt_only_8b_outer",
    "1b: DeepMath only": "Qwen3-8B-mr_deepmath_8b_outer",
    "v3en outer (all -> en)": "Qwen3-8B-mt_v3en_8b_outer",
    "v3bi outer (X <-> en)": "Qwen3-8B-mt_v3bi_8b_outer",
    "layers 4:4": "Qwen3-8B-mt_v3_8b_b4_t4",
    "layers 0:9 (top)": "Qwen3-8B-mt_v3_8b_b0_t9",
    "layers 9:0 (bottom)": "Qwen3-8B-mt_v3_8b_b9_t0",
    "layers 0:18 (top)": "Qwen3-8B-mt_v3_8b_b0_t18",
    "layers 18:0 (bottom)": "Qwen3-8B-mt_v3_8b_b18_t0",
    "layers 13:13": "Qwen3-8B-mt_v3_8b_b13_t13",
    "layers 18:18 (all)": "Qwen3-8B-mt_v3_8b_all",
}
p = argparse.ArgumentParser()
p.add_argument("--level", default="low")
args = p.parse_args()


def complete(d: Path) -> bool:  # summary.json is written after every (version, language): require all predictions
    return all((d / v / f"predictions_{l}.jsonl").exists()
               for k, v in VERSIONS.items() for l in (LANGS if k == "native" else LANGS[1:]))


def seed_dirs(name: str) -> dict[int, Path]:
    out = {}
    base = ROOT / f"{name}__polymath-{args.level}"
    if complete(base):
        out[42] = base
    for d in ROOT.glob(f"{name}__polymath-{args.level}__seed*"):
        if complete(d):
            out[int(re.search(r"seed(\d+)$", d.name).group(1))] = d
    return out


def mean_correct(dirs: dict[int, Path], seeds: list[int], version: str, lang: str) -> tuple[pd.Series, list[float]]:
    per = [load_correct(dirs[s], version, lang, METRIC) for s in seeds]
    return pd.concat(per, axis=1).mean(axis=1), [x.mean() for x in per]


ref = seed_dirs(MODELS["Qwen3-8B"])
md = [__doc__.split("\n\n")[0].replace("\n", " "), "",
      f"PolyMath-{args.level}, thinking mode (c1, 0.6 / 0.95 / 20, 32k tokens), {METRIC}. Cell: mean acc over seeds "
      "(delta to Qwen3-8B in pp [paired 95% CI]) ; sd over seeds. n = number of seeds used.", ""]
for key, version in VERSIONS.items():
    langs = LANGS if key == "native" else LANGS[1:]
    md += [f"## {key} instruction", "", "| model | n | " + " | ".join(langs) + " | mean |",
           "|:--|--:|" + ":--|" * len(langs) + "--:|"]
    for label, name in MODELS.items():
        dirs = seed_dirs(name)
        seeds = sorted(set(dirs) & set(ref))
        if not seeds:
            md.append(f"| {label} | 0 | " + " | ".join("pending" for _ in langs) + " | |")
            continue
        cells, accs = [], []
        for l in langs:
            m, per = mean_correct(dirs, seeds, version, l)
            sd = pd.Series(per).std(ddof=1) if len(per) > 1 else float("nan")
            accs.append(m.mean())
            if label == "Qwen3-8B":
                cells.append(f"{m.mean():.3f} ; {sd:.3f}")
                continue
            b, _ = mean_correct(ref, seeds, version, l)
            d, lo, hi = paired_delta(m, b)
            cells.append(f"{m.mean():.3f} ({100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}])"
                         f"{'*' if lo > 0 or hi < 0 else ''} ; {sd:.3f}")
        md.append(f"| {label} | {len(seeds)} | " + " | ".join(cells) + f" | {sum(accs) / len(accs):.3f} |")
    md.append("")
out = ROOT / f"seed_results_{args.level}.md"
out.write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"-> {out}")
