"""PolyMath-medium in thinking mode (scripts/eval_polymath_thinking.sh): Qwen3-8B and its MT LoRA v3 models
(every outputs/eval/polymath_thinking/Qwen3-8B-mt_*__polymath-medium), next to the base models (v7 8-shot greedy,
outputs/eval/polymath_4b_v2 / polymath_v2_scale).

    python scripts/polymath_thinking_compare.py   -> outputs/eval/polymath_thinking/results.md

Language of reasoning / answer: GlotLID v3 ($MMR_MODEL_ROOT/glotlid/model.bin) on the text before / after </think>
(LaTeX and numbers stripped), share of completions whose top label is the test language / English.
"""
import json
import os
import re
from pathlib import Path

import fasttext

from mmr.mt_results import fmt_seed_cell, seed_cell

ROOT = Path("outputs/eval/polymath_thinking")
OUT = ROOT / "results.md"
LEVELS = ["low", "medium"]
LEVEL = "medium"  # set by the loop at the end
THINK = ["Qwen3-8B"] + sorted(p.name.removesuffix("__polymath-medium")
                             for p in ROOT.glob("Qwen3-8B-mt_*__polymath-medium") if (p / "summary.json").exists())
BASE = {"Qwen3-4B-Base (v7 8-shot)": "outputs/eval/polymath_4b_v2/Qwen3-4B-Base__polymath-{level}",
        "Qwen3-8B-Base (v7 8-shot)": "outputs/eval/polymath_v2_scale/Qwen3-8B-Base__polymath-{level}"}
VERSIONS = {"native": ("c1-native_cot_boxed", "v7-native_cot_boxed"), "en": ("c1-en_cot_boxed", "v7-en_cot_boxed")}
LANGS = ["en", "de", "sw", "uzn", "hsb", "dsb"]
GLOT = {"en": "eng_Latn", "de": "deu_Latn", "sw": "swh_Latn", "uzn": "uzn_Latn", "hsb": "hsb_Latn", "dsb": "dsb_Latn"}
METRIC = "acc_math_verify_robust"
lid = fasttext.load_model(str(Path(os.environ.get("MMR_MODEL_ROOT", Path(os.environ.get("WORK", Path.home())) / "mmr" / "models")) / "glotlid/model.bin"))


def run(m: str) -> Path:
    return ROOT / f"{m}__polymath-{LEVEL}"


def langs_for(key: str) -> list[str]:
    return [l for l in LANGS if key != "en" or l != "en"]


def lang_of(text: str) -> str | None:
    text = re.sub(r"\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)|\\[a-zA-Z]+|[0-9{}^_=+\-*/()\[\]]", " ", text, flags=re.S)
    text = " ".join(text.split())
    if len(text) < 40:
        return None
    return lid.f.predict(text[:5000], 1, 0.0, "strict")[0][1].removeprefix("__label__")  # fasttext + numpy 2


def header(cols: list[str]) -> list[str]:
    return ["| model | " + " | ".join(cols) + " |", "|:--" * (len(cols) + 1) + "|"]


def acc_table(key: str) -> str:
    """Thinking rows: multi-seed (mmr.mt_results.seed_cell, the seeds the run and Qwen3-8B both have)."""
    langs = langs_for(key)
    out = ["| model | seeds | " + " | ".join(langs + ["mean"]) + " |", "|:--|--:" + "|:--" * (len(langs) + 1) + "|"]
    for label, path in BASE.items():
        s = json.loads((Path(path.format(level=LEVEL)) / "summary.json").read_text())[VERSIONS[key][1]]
        accs = [s[l][METRIC] for l in langs]
        out.append(f"| {label} | 1 | " + " | ".join(f"{a:.3f}" for a in accs) + f" | {sum(accs) / len(accs):.3f} |")
    ref, v = THINK[0], VERSIONS[key][0]
    res = {m: [seed_cell(run(m), run(ref), v, l, METRIC) for l in langs] for m in THINK}
    rows = [(f"{ref} (c1 thinking)", res[ref])]
    if max(c["n"] for c in res[ref]) > 1 and any(c["n"] == 1 for cs in res.values() for c in cs if c):
        rows.append((f"{ref}, seed 42 only (reference of the 1-seed rows)",
                     [seed_cell(run(ref), run(ref), v, l, METRIC, only=[42]) for l in langs]))
    rows += [(f"{m} (c1 thinking)", res[m]) for m in THINK[1:]]
    for label, cs in rows:
        ns = "/".join(map(str, sorted({c["n"] for c in cs if c})))
        mean = f"{sum(c['acc'] for c in cs) / len(cs):.3f}" if all(cs) else "-"
        out.append(f"| {label} | {ns} | " + " | ".join(fmt_seed_cell(c) for c in cs) + f" | {mean} |")
    return "\n".join(out) + "\n"


def format_table(key: str) -> str:
    """truncated / no </think> / no boxed answer after </think> (strict no-answer)."""
    langs = langs_for(key)
    out = header(langs)
    for m in THINK:
        cells = []
        for l in langs:
            rows = [json.loads(x) for x in (run(m) / VERSIONS[key][0] / f"predictions_{l}.jsonl").open()]
            n = len(rows)
            cells.append(f"{sum(r['truncated'] for r in rows) / n:.3f} / {sum(not r['has_final'] for r in rows) / n:.3f}"
                         f" / {sum(r['pred'] is None for r in rows) / n:.3f}")
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def lang_table(key: str) -> str:
    """reasoning: test lang / en; answer (after </think>): test lang / en."""
    langs = langs_for(key)
    out = header(langs)
    for m in THINK:
        cells = []
        for l in langs:
            rows = [json.loads(x) for x in (run(m) / VERSIONS[key][0] / f"predictions_{l}.jsonl").open()]
            think = [lang_of(r["completion"].partition("</think>")[0]) for r in rows]
            ans = [lang_of(r["completion"].partition("</think>")[2]) for r in rows if r["has_final"]]

            def share(xs, code):
                xs = [x for x in xs if x]
                return sum(x == code for x in xs) / max(len(xs), 1)
            cells.append(f"{share(think, GLOT[l]):.2f} / {share(think, 'eng_Latn'):.2f} ; "
                         f"{share(ans, GLOT[l]):.2f} / {share(ans, 'eng_Latn'):.2f}")
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


md = ["# PolyMath low / medium: Qwen3-8B thinking mode (+ MT LoRA v3) vs base models\n",
      "Thinking: prompt set c1 (zero-shot chat), enable_thinking, temperature 0.6 / top_p 0.95 / top_k 20, max 32768 new tokens, strict = \\boxed after </think> (scripts/eval_polymath_thinking.sh). MT LoRA v3: "
      "configs/train_mt_v3_8b_{all,outer}.yaml, checkpoint by dev chrF++ + dev MR (scripts/select_checkpoint_mt_mr.py). "
      "Base: v7 MGSM 8-shot, greedy, max 2560 (low) / 4096 (medium) (not the same prompt / decoding: only a reference). "
      "Metric math_verify_robust. Thinking accuracy cells: mean over the sampling seeds that the run and Qwen3-8B both "
      "have (column seeds: seed 42 + the __seed<s> runs), delta to Qwen3-8B in pp [paired 95% CI over the problems], "
      "* = CI excludes 0. Format and language tables: seed 42 only. "
      "Generated by scripts/polymath_thinking_compare.py.\n"]
for LEVEL in LEVELS:
    md.append(f"# PolyMath-{LEVEL}\n")
    for key in VERSIONS:
        md += [f"## {LEVEL}: accuracy, {key} instruction\n", acc_table(key)]
    md.append(f"## {LEVEL}: format: truncated / no </think> / no \\boxed after </think>\n")
    for key in VERSIONS:
        md += [f"### {key} instruction\n", format_table(key)]
    md.append(f"## {LEVEL}: language (GlotLID): reasoning test lang / en ; answer test lang / en\n")
    for key in VERSIONS:
        md += [f"### {key} instruction\n", lang_table(key)]
OUT.write_text("\n".join(md), encoding="utf-8")
print(f"-> {OUT}")
