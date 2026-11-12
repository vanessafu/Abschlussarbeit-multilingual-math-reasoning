"""Tables for scripts/run_polymath_4b.sh: Qwen3-4B-Base vs its MT LoRA models on PolyMath low / medium.

    python scripts/polymath_results.py                 # Qwen3-4B-Base (scripts/run_polymath_4b.sh)
    -> results/qwen4b-low-include-ha.md, results/qwen4b-medium.md
    python scripts/polymath_results.py --preset 4bi    # Qwen3-4B-Instruct-2507 (scripts/run_polymath_4bi.sh)
    -> results/qwen4bi-low-include-ha.md, results/qwen4bi-medium.md
    --metric math_verify_robust: tables with the robust scoring (mmr.scoring), files get the suffix "_robust"

Cells: accuracy (math_verify), and for the MT models the difference to the base model in pp with a paired 95% CI
over the same 125 questions (as mmr.mt_results); * = CI excludes 0.
"""
import argparse
import json
from pathlib import Path

from mmr.mt_results import load_correct, paired_delta

PRESETS = {}
PRESETS["4b"] = (Path("outputs/eval/polymath_4b"), "Qwen3-4B-Base", "qwen4b", {  # run name prefix -> row label
    "Qwen3-4B-Base": "base model",
    "Qwen3-4B-Base-mt_v1_4b_all": "mt_v1_4b_all (step 1875 = final)",
    "Qwen3-4B-Base-mt_v1_4b_middle": "mt_v1_4b_middle (step 1800, dev chrF++)",
    "Qwen3-4B-Base-mt_v1_4b_middle-step1875": "mt_v1_4b_middle (step 1875, final)",
    "Qwen3-4B-Base-mt_v1_4b_outer": "mt_v1_4b_outer (step 1875 = final)",
})
PRESETS["4bi"] = (Path("outputs/eval/polymath_4b_instruct"), "Qwen3-4B-Instruct-2507", "qwen4bi", {
    "Qwen3-4B-Instruct-2507": "base model",
    "Qwen3-4B-Instruct-2507-mt_v1_4bi_all": "mt_v1_4bi_all (dev chrF++ step)",
    "Qwen3-4B-Instruct-2507-mt_v1_4bi_middle": "mt_v1_4bi_middle (step 1875, dev chrF++ = final)",
    "Qwen3-4B-Instruct-2507-mt_v1_4bi_outer": "mt_v1_4bi_outer (step 1800, dev chrF++)",
})
PRESETS["4b_v2"] = (Path("outputs/eval/polymath_4b_v2"), "Qwen3-4B-Base", "qwen4b-v2", {
    "Qwen3-4B-Base": "base model",
    "Qwen3-4B-Base-mt_v2_4b_all": "mt_v2_4b_all (dev chrF++ step)",
    "Qwen3-4B-Base-mt_v2_4b_outer": "mt_v2_4b_outer (dev chrF++ step)",
})
# v2 (sw / uz -> en, hsb / dsb -> de): no Hausa, Upper / Lower Sorbian instead
V2_LANGS = {"low": ["en", "de", "sw", "uzn", "hsb", "dsb"], "medium": ["en", "de", "sw", "uzn", "hsb", "dsb"]}
ap = argparse.ArgumentParser()
ap.add_argument("--preset", choices=list(PRESETS), default="4b")
ap.add_argument("--metric", default="math_verify", choices=["math_verify", "math_verify_robust"])
args = ap.parse_args()
RUNS, BASE, PREFIX, MODELS = PRESETS[args.preset]
SCRIPT = "scripts/run_mt_v2_4b.sh" if args.preset == "4b_v2" else f"scripts/run_polymath_{args.preset}.sh"
SUFFIX = "" if args.metric == "math_verify" else "_robust"
VERSIONS = ["v7-native_cot_boxed", "v7-en_cot_boxed"]
LEVELS = {
    "low": (f"results/{PREFIX}-low-include-ha{SUFFIX}.md", ["en", "de", "ha", "sw", "uzn"], 2560, """\
Data: data/test/polymath/low.jsonl (scripts/prepare_polymath.py). en / de / sw = PolyMath-low (Qwen/PolyMath), which
is identical to the first 125 MGSM test problems; uzn = PluraMath "uz" (tum-nlp/PluraMath, direct translation, not
the localized MGSM uzn); ha = AfriMGSM (data/test/mgsm, fixed) for the same 125 problems, since neither PolyMath nor
PluraMath has Hausa. So en / de / sw / ha are a subset of the earlier MGSM eval (outputs/eval/mt_lora_4b)."""),
    "medium": (f"results/{PREFIX}-medium{SUFFIX}.md", ["en", "de", "sw", "uzn"], 4096, """\
Data: data/test/polymath/medium.jsonl (scripts/prepare_polymath.py). en / de / sw = PolyMath-medium (Qwen/PolyMath);
uzn = PluraMath "uz" (tum-nlp/PluraMath). LaTeX answers. Two gold answers are malformed and cannot be matched by
math_verify even by a correct answer (`$b \\geq $-\\frac{2}{3}$` and a 3x3 matrix), so the maximum is 123/125 = 0.984. No answer = the completion hit the 4096-token limit, mostly a greedy repetition loop
(checked for base and outer, v7-native en / sw), so a higher limit would recover few of them."""),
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
                key = "no_answer_rate_robust" if args.metric.endswith("_robust") else "no_answer_rate"
                cells.append(f"{summary[l].get(key, float('nan')):.3f}")
                continue
            acc = summary[l][f"acc_{args.metric}"]
            if m == BASE or not (runs[BASE] / "summary.json").exists():
                cells.append(f"{acc:.3f}")
                continue
            d, lo, hi = paired_delta(load_correct(runs[m], version, l, f"acc_{args.metric}"),
                                     load_correct(runs[BASE], version, l, f"acc_{args.metric}"))
            star = "*" if lo > 0 or hi < 0 else ""
            cells.append(f"{acc:.3f} ({100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]){star}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


for level, (path, langs, tokens, note) in LEVELS.items():
    if args.preset == "4b_v2":
        path, langs = f"results/{PREFIX}-{level}{SUFFIX}.md", V2_LANGS[level]
        note = (f"Data: data/test/polymath/{level}.jsonl; hsb / dsb = PolyMath {level} in Upper / Lower Sorbian "
                "(data/polymath/<level>/{hsb,dsb}); their v7 exemplars translated by hand from German "
                "(data/test/mgsm/{hsb,dsb}.fewshot.jsonl). MT LoRA v2: sw / uz -> en, hsb / dsb -> de, 20k rows each.")
    md = [f"# {BASE} + MT LoRA on PolyMath-{level} (125 problems), {args.metric}\n",
          note + "\n",
          f"Prompts v7 (MGSM 8-shot, as the MGSM eval"
          + (", examples in the system turn, problem in the user turn" if args.preset == "4bi" else "")
          + f"), greedy, max {tokens} new tokens, {args.metric}. Runs: "
          f"{RUNS}/<model>__polymath-{level} ({SCRIPT}). Cells: acc (delta to base model in pp "
          "[paired 95% CI]), * = CI excludes 0.\n"]
    for version in VERSIONS:
        md += [f"## {version}\n", table(level, version, langs, "acc")]
    md.append("## No-answer rate (no \\boxed{} in the completion)\n")
    for version in VERSIONS:
        md += [f"### {version}\n", table(level, version, langs, "no_answer_rate")]
    Path(path).write_text("\n".join(md), encoding="utf-8")
    print(f"-> {path}")
