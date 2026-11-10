"""Tables for gpt-oss-20b + MT LoRA (scripts/run_goss.sh, scripts/run_goss_baseline.sh):

    python scripts/goss_results.py   -> results/goss-polymath.md

PolyMath low / medium: accuracy per prompt version x language (math_verify_robust, then strict math_verify), MT
models with the difference to the base model in pp [paired 95% CI], * = CI excludes 0; truncation / no-final rates;
dev chrF++ (base = step 0, final step) from <output_dir>/dev_chrf.json.
"""
import json
from pathlib import Path

from mmr.mt_results import load_correct, paired_delta

RUNS = Path("outputs/eval/polymath_goss")
CKPT = Path("/home/atuin/b279bb/b279bb39/mmr/checkpoints")
BASE = "gpt-oss-20b"
MODELS = {BASE: "base model", f"{BASE}-mt_goss_all": "LoRA all", f"{BASE}-mt_goss_middle": "LoRA middle (6-17)",
          f"{BASE}-mt_goss_outer": "LoRA outer (0-5 + 18-23)"}
VERSIONS = ["c1-native_cot_boxed", "c1-en_cot_boxed"]
LANGS = ["en", "de", "sw", "uzn", "hsb", "dsb"]


def summary(m: str, level: str) -> dict | None:
    p = RUNS / f"{m}__polymath-{level}" / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def acc_table(level: str, version: str, metric: str) -> list[str]:
    langs = [l for l in LANGS if version != "c1-en_cot_boxed" or l != "en"]
    out = ["| model | " + " | ".join(langs) + " | mean |", "|:--" * (len(langs) + 2) + "|"]
    base_dir = RUNS / f"{BASE}__polymath-{level}"
    for m, label in MODELS.items():
        s = summary(m, level)
        if s is None or version not in s:
            out.append(f"| {label} | " + " | ".join("-" for _ in langs) + " | - |")
            continue
        cells = []
        for l in langs:
            acc = s[version][l][f"acc_{metric}"]
            if m == BASE or summary(BASE, level) is None:
                cells.append(f"{acc:.3f}")
                continue
            d, lo, hi = paired_delta(load_correct(RUNS / f"{m}__polymath-{level}", version, l, f"acc_{metric}"),
                                     load_correct(base_dir, version, l, f"acc_{metric}"))
            cells.append(f"{acc:.3f} ({100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]){'*' if lo > 0 or hi < 0 else ''}")
        mean = sum(s[version][l][f"acc_{metric}"] for l in langs) / len(langs)
        out.append(f"| {label} | " + " | ".join(cells) + f" | {mean:.3f} |")
    return out


def rate_table(level: str, version: str) -> list[str]:
    """per language: truncated rate / share of completions without a final-channel message."""
    langs = [l for l in LANGS if version != "c1-en_cot_boxed" or l != "en"]
    out = ["| model | " + " | ".join(langs) + " |", "|:--" * (len(langs) + 1) + "|"]
    for m, label in MODELS.items():
        d = RUNS / f"{m}__polymath-{level}" / version
        if not d.exists():
            continue
        cells = []
        for l in langs:
            rows = [json.loads(x) for x in open(d / f"predictions_{l}.jsonl")]
            tr = sum(r["truncated"] for r in rows) / len(rows)
            nf = sum(not r.get("has_final", True) for r in rows) / len(rows)
            cells.append(f"{tr:.2f} / {nf:.2f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return out


md = ["# gpt-oss-20b + MT LoRA: PolyMath low / medium (125 problems each)\n",
      "MT LoRA: sw -> en, uz -> en (40k rows each), hsb -> de (23k), dsb -> de (30k), zero-shot chat MT, 1 epoch, "
      "final checkpoint (configs/train_mt_goss_*.yaml). MR: prompt set c1 (zero-shot chat; native = system "
      "\"Reason step by step\", en = \"Reason step by step in English\"), reasoning effort low, greedy, max 8192 new "
      "tokens. strict = \\boxed in the final-channel message; robust = mmr.scoring robust extraction (falls back to "
      "the reasoning only when the model ended without a final message). Cells: acc (delta to base in pp [paired 95% "
      "CI]), * = CI excludes 0.\n"]
for level in ["low", "medium"]:
    for metric in ["math_verify_robust", "math_verify"]:
        md.append(f"## PolyMath-{level}, {metric}\n")
        for v in VERSIONS:
            md += [f"### {v}\n", *acc_table(level, v, metric), ""]
    md.append(f"## PolyMath-{level}: truncated / no final message\n")
    for v in VERSIONS:
        md += [f"### {v}\n", *rate_table(level, v), ""]

md.append("## dev chrF++ (200 sentences per language; step 0 = base model)\n")
md += ["| run | step | sw | uz | hsb | dsb | mean | empty |", "|:--|--:|--:|--:|--:|--:|--:|--:|"]
for v in ["all", "middle", "outer"]:
    p = CKPT / f"mt_goss_{v}" / "dev_chrf.json"
    if p.exists():
        for step, r in json.loads(p.read_text()).items():
            md.append(f"| {v} | {step} | {r.get('sw', '-')} | {r.get('uz', '-')} | {r.get('hsb', '-')} | "
                      f"{r.get('dsb', '-')} | {r['mean']} | {r['empty_rate']} |")
Path("results/goss-polymath.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("-> results/goss-polymath.md")
