"""Control experiments for MT LoRA v3 outer on Qwen3-8B (scripts/run_controls.sh), PolyMath low / medium in thinking
mode (c1, sampling, 32k tokens), math_verify_robust; every cell: acc (delta to Qwen3-8B in pp [paired 95% CI],
* = CI excludes 0). Runs that are not finished are listed as pending.

    python scripts/control_results.py   -> outputs/eval/control_results.md

1. training controls: is the v3 gain from MT, or from the math replay / math training?
2. translate-test: an MT system translates the problem first, Qwen3-8B solves the translation (no training)
"""
import json
from pathlib import Path

import yaml

from mmr.mt_results import load_correct, paired_delta

PM = Path("outputs/eval/polymath_thinking")
TT = Path("outputs/eval/translate_test")
CK = Path("/home/atuin/b279bb/b279bb39/mmr/checkpoints")
OUT = Path("outputs/eval/control_results.md")
METRIC = "acc_math_verify_robust"
LANGS = ["en", "de", "sw", "uzn", "hsb", "dsb"]
NATIVE, EN = "c1-native_cot_boxed", "c1-en_cot_boxed"
REF = PM / "Qwen3-8B__polymath-{level}"
TRAIN = {  # label -> (eval dir, checkpoint dir)
    "Qwen3-8B (no training)": (REF, None),
    "v3 outer: MT + replay": (PM / "Qwen3-8B-mt_v3_8b_outer__polymath-{level}", "mt_v3_8b_outer"),
    "1a: replay only (en + de MR)": (PM / "Qwen3-8B-mr_replay_8b_outer__polymath-{level}", "mr_replay_8b_outer"),
    "1b: DeepMath only (en MR)": (PM / "Qwen3-8B-mr_deepmath_8b_outer__polymath-{level}", "mr_deepmath_8b_outer"),
    "2B stage 1: MT only": (PM / "Qwen3-8B-mt_only_8b_outer__polymath-{level}", "mt_only_8b_outer"),
    "2B: MT, then DeepMath": (PM / "Qwen3-8B-mt_only_8b_outer-mt_only_then_deepmath_8b_outer__polymath-{level}",
                              "mt_only_then_deepmath_8b_outer"),
}
TRANSLATE = {  # label -> (translate-test name, note)
    "NLLB-200 3.3B -> en": ("nllb-200-3.3B", "hsb fed as Czech, dsb as Polish (no Sorbian in NLLB)"),
    "Qwen3-8B -> en": ("qwen3-8b", "self-translation, non-thinking, greedy"),
    "MT LoRA v3 outer -> en": ("mt_v3_8b_outer", "hsb / dsb -> en is not a trained direction"),
    "MT LoRA v3 outer -> pivot": ("mt_v3_8b_outer-pivot", "trained directions: sw / uzn -> en, hsb / dsb -> de"),
}


def summary(d: Path) -> dict | None:
    f = d / "summary.json"
    return json.loads(f.read_text()) if f.exists() else None


def cell(d: Path, version: str, lang: str, ref: Path, ref_version: str = NATIVE) -> str | None:
    s = summary(d)
    if not s or lang not in s.get(version, {}):
        return None
    a = s[version][lang][METRIC]
    if d == ref and version == ref_version:
        return f"{a:.3f}"
    m, lo, hi = paired_delta(load_correct(d, version, lang, METRIC), load_correct(ref, ref_version, lang, METRIC))
    return f"{a:.3f} ({100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]){'*' if lo > 0 or hi < 0 else ''}"


def table(rows: list[tuple[str, Path, str]], langs: list[str], ref: Path, ref_version: str = NATIVE) -> list[str]:
    out = ["| model | " + " | ".join(langs) + " | mean |", "|:--" * (len(langs) + 2) + "|"]
    for label, d, version in rows:
        cells = [cell(d, version, l, ref, ref_version) for l in langs]
        if all(c is None for c in cells):
            out.append(f"| {label} | " + " | ".join("pending" for _ in langs) + " | |")
            continue
        s = summary(d)[version]
        accs = [s[l][METRIC] for l in langs if l in s]
        mean = f"{sum(accs) / len(accs):.3f}" if len(accs) == len(langs) else ""
        out.append(f"| {label} | " + " | ".join(c or "-" for c in cells) + f" | {mean} |")
    return out


def dev_row(label: str, run: str | None) -> str:
    if run is None:
        return ""
    f = CK / run / "dev_scores.json"
    if not f.exists():
        return f"| {label} | pending | | | | |"
    r = json.loads(f.read_text())
    best = r.get("best")
    s, s0 = r[str(best)], r["0"]
    fmt = max(v["no_think_close"] for v in s["format"].values())
    chrf = " / ".join(f"{s['chrf'][k]:.1f}" for k in ["sw", "uz", "hsb", "dsb"])
    base = yaml.safe_load(open(next(Path("configs").rglob(f"*{run}.yaml"))))["model"]["path"]
    return (f"| {label} | {best} | {chrf} ({s['chrf']['mean']:.2f}; step 0 {s0['chrf']['mean']:.2f}) | "
            f"{s['mr']['mean']:.2f} (step 0 {s0['mr']['mean']:.2f}) | {fmt:.3f} | {Path(base).name} |")


def translation_stats(name: str) -> list[str]:
    out = []
    for level in ["low", "medium"]:
        f = Path("data/test/polymath_tt") / name / f"{level}.meta.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(x) for x in open(f)]
        parts = []
        for l in dict.fromkeys(r["lang"] for r in rows):
            m = [r for r in rows if r["lang"] == l]
            n_math = sum(r["n_math"] for r in m)
            parts.append(f"{l}->{m[0]['tgt']}: lost formulas {sum(r['lost_math'] for r in m)}/{n_math}, "
                         f"truncated {sum(r['truncated'] for r in m)}")
        out.append(f"- {level}: " + "; ".join(parts))
    return out


md = [__doc__.split("\n\n")[0].replace("\n", " "), ""]
md += ["# 1. Training controls (outer LoRA, r 16, lr 1e-4, 1 epoch, checkpoint by dev chrF++ + dev MR)", "",
       "## Dev scores of the selected checkpoint", "",
       "| run | step | dev chrF++ sw / uz / hsb / dsb (mean) | dev MR mean | no </think> (max) | base |",
       "|:--|--:|:--|:--|--:|:--|"]
md += [r for label, (_, run) in TRAIN.items() if (r := dev_row(label, run))]
for level in ["low", "medium"]:
    ref = Path(str(REF).format(level=level))
    for key, version, langs in [("native", NATIVE, LANGS), ("en", EN, LANGS[1:])]:
        md += ["", f"## PolyMath-{level}, {key} instruction", ""]
        md += table([(label, Path(str(d).format(level=level)), version) for label, (d, _) in TRAIN.items()],
                    langs, ref, version)

md += ["", "# 2. Translate-test (Qwen3-8B solves the translation; deltas vs Qwen3-8B on the original, native)", ""]
for label, (name, note) in TRANSLATE.items():
    md.append(f"- **{label}** (`{name}`): {note}")
    md += ["  " + x for x in translation_stats(name)]
for level in ["low", "medium"]:
    ref = Path(str(REF).format(level=level))
    rows = [("Qwen3-8B direct (native instruction)", ref, NATIVE),
            ("Qwen3-8B direct (en instruction)", ref, EN),
            ("v3 outer direct (native instruction)", Path(str(TRAIN["v3 outer: MT + replay"][0]).format(level=level)), NATIVE)]
    rows += [(f"translate-test: {label}", TT / f"Qwen3-8B-tt_{name}__polymath-{level}", NATIVE)
             for label, (name, _) in TRANSLATE.items()]
    md += ["", f"## PolyMath-{level}", ""] + table(rows, LANGS[1:], ref, NATIVE)

OUT.write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"\n-> {OUT}")
