"""Tables for scripts/run_polymath_4b.sh: Qwen3-4B-Base vs its MT LoRA models on PolyMath low / medium.

    python scripts/polymath_results.py
    -> results/qwen4b-low-include-ha.md, results/qwen4b-medium.md

Cells: accuracy (math_verify), and for the MT models the difference to the base model in pp with a paired 95% CI
over the same 125 questions (as mmr.mt_results); * = CI excludes 0.
"""
import json
from pathlib import Path

from mmr.mt_results import load_correct, paired_delta

RUNS = Path("outputs/eval/polymath_4b")
MODELS = {  # run name prefix -> row label
    "Qwen3-4B-Base": "base model",
    "Qwen3-4B-Base-mt_v1_4b_all": "mt_v1_4b_all (step 1875 = final)",
    "Qwen3-4B-Base-mt_v1_4b_middle": "mt_v1_4b_middle (step 1800, dev chrF++)",
    "Qwen3-4B-Base-mt_v1_4b_middle-step1875": "mt_v1_4b_middle (step 1875, final)",
    "Qwen3-4B-Base-mt_v1_4b_outer": "mt_v1_4b_outer (step 1875 = final)",
}
VERSIONS = ["v7-native_cot_boxed", "v7-en_cot_boxed"]
LEVELS = {
    "low": ("results/qwen4b-low-include-ha.md", ["en", "de", "ha", "sw", "uzn"], 2560, """\
Data: data/test/polymath/low.jsonl (scripts/prepare_polymath.py). en / de / sw = PolyMath-low (Qwen/PolyMath), which
is identical to the first 125 MGSM test problems; uzn = PluraMath "uz" (tum-nlp/PluraMath, direct translation, not
the localized MGSM uzn); ha = AfriMGSM (data/test/mgsm, fixed) for the same 125 problems, since neither PolyMath nor
PluraMath has Hausa. So en / de / sw / ha are a subset of the earlier MGSM eval (outputs/eval/mt_lora_4b)."""),
    "medium": ("results/qwen4b-medium.md", ["en", "de", "sw", "uzn"], 4096, """\
Data: data/test/polymath/medium.jsonl (scripts/prepare_polymath.py). en / de / sw = PolyMath-medium (Qwen/PolyMath);
uzn = PluraMath "uz" (tum-nlp/PluraMath). LaTeX answers. Two gold answers are malformed and cannot be matched by
math_verify even by a correct answer (`$b \\geq $-\\frac{2}{3}$` and a 3x3 matrix), so the maximum is 123/125 = 0.984."""),
}


def table(level: str, version: str, langs: list[str], value: str) -> str:
    runs = {m: RUNS / f"{m}__polymath-{level}" for m in MODELS}
    langs = [l for l in langs if version != "v7-en_cot_boxed" or l != "en"]  # en instruction: no en test
    out = ["| model | " + " | ".join(langs) + " |", "|:--" * (len(langs) + 1) + "|"]
    for m, label in MODELS.items():
        if not (runs[m] / "summary.json").exists():
            out.append(f"| {label} | " + " | ".join("-" for _ in langs) + " |")
            continue
        summary = json.loads((runs[m] / "summary.json").read_text())[version]
        cells = []
        for l in langs:
            if value == "no_answer_rate":
                cells.append(f"{summary[l]['no_answer_rate']:.3f}")
                continue
            acc = summary[l]["acc_math_verify"]
            if m == "Qwen3-4B-Base" or not (runs["Qwen3-4B-Base"] / "summary.json").exists():
                cells.append(f"{acc:.3f}")
                continue
            d, lo, hi = paired_delta(load_correct(runs[m], version, l), load_correct(runs["Qwen3-4B-Base"], version, l))
            star = "*" if lo > 0 or hi < 0 else ""
            cells.append(f"{acc:.3f} ({100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]){star}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


for level, (path, langs, tokens, note) in LEVELS.items():
    md = [f"# Qwen3-4B-Base + MT LoRA on PolyMath-{level} (125 problems)\n",
          note + "\n",
          f"Prompts v7 (MGSM 8-shot, as the MGSM eval), greedy, max {tokens} new tokens, math_verify. Runs: "
          f"{RUNS}/<model>__polymath-{level} (scripts/run_polymath_4b.sh). Cells: acc (delta to base model in pp "
          "[paired 95% CI]), * = CI excludes 0.\n"]
    for version in VERSIONS:
        md += [f"## {version}\n", table(level, version, langs, "acc")]
    md.append("## No-answer rate (no \\boxed{} in the completion)\n")
    for version in VERSIONS:
        md += [f"### {version}\n", table(level, version, langs, "no_answer_rate")]
    Path(path).write_text("\n".join(md), encoding="utf-8")
    print(f"-> {path}")
