"""Language of the thinking (text before </think>) and of the answer (after </think>) for every Qwen3-8B thinking-mode
PolyMath run: base, MT LoRA v3 (all / outer), the control runs (scripts/run_controls.sh) and translate-test.

Paragraph level: the completion part is split at blank lines, LaTeX / numbers / symbols are stripped, every paragraph
with >= 40 letters is labelled by GlotLID v3 ($MMR_MODEL_ROOT/glotlid/model.bin) and counted by its length in
characters -> per completion the share of its text in the test language / English / German / other (a mixed-language CoT is split, not
given one label), averaged over completions (each counts once). Translate-test rows: "test language" is the language of the original problem.

    python scripts/cot_language.py   -> outputs/eval/cot_language.md
"""
import json
import os
import re
from collections import Counter
from pathlib import Path

import fasttext

PM, TT = Path("outputs/eval/polymath_thinking"), Path("outputs/eval/translate_test")
OUT = Path("outputs/eval/cot_language.md")
LANGS = ["en", "de", "sw", "uzn", "hsb", "dsb"]
GLOT = {"en": "eng_Latn", "de": "deu_Latn", "sw": "swh_Latn", "uzn": "uzn_Latn", "hsb": "hsb_Latn", "dsb": "dsb_Latn"}
RUNS = {  # label -> eval dir pattern
    "Qwen3-8B": PM / "Qwen3-8B__polymath-{level}",
    "v3 all (MT + replay)": PM / "Qwen3-8B-mt_v3_8b_all__polymath-{level}",
    "v3 outer (MT + replay)": PM / "Qwen3-8B-mt_v3_8b_outer__polymath-{level}",
    "1a replay only": PM / "Qwen3-8B-mr_replay_8b_outer__polymath-{level}",
    "1b DeepMath only": PM / "Qwen3-8B-mr_deepmath_8b_outer__polymath-{level}",
    "2B stage 1 MT only": PM / "Qwen3-8B-mt_only_8b_outer__polymath-{level}",
    "2B MT -> DeepMath": PM / "Qwen3-8B-mt_only_8b_outer-mt_only_then_deepmath_8b_outer__polymath-{level}",
    "TT NLLB -> en": TT / "Qwen3-8B-tt_nllb-200-3.3B__polymath-{level}",
    "TT Qwen3-8B -> en": TT / "Qwen3-8B-tt_qwen3-8b__polymath-{level}",
    "TT v3 outer -> en": TT / "Qwen3-8B-tt_mt_v3_8b_outer__polymath-{level}",
    "TT v3 outer -> pivot": TT / "Qwen3-8B-tt_mt_v3_8b_outer-pivot__polymath-{level}",
}
VERSIONS = {"native": "c1-native_cot_boxed", "en": "c1-en_cot_boxed"}
root = Path(os.environ.get("MMR_MODEL_ROOT", Path(os.environ.get("WORK", Path.home())) / "mmr" / "models"))
glot = next((p for p in [root / "glotlid/model.bin", Path("/home/atuin/b279bb/b279bb39/mmr/models/glotlid/model.bin")]
             if p.exists()))
lid = fasttext.load_model(str(glot))
STRIP = re.compile(r"\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)|\\[a-zA-Z]+|[0-9{}^_=+\-*/()\[\]<>|.,:;!?\"%&#~`]", re.S)


def shares(text: str) -> Counter:
    c = Counter()
    for para in re.split(r"\n\s*\n", text):
        t = " ".join(STRIP.sub(" ", para).split())
        if sum(ch.isalpha() for ch in t) < 40:
            continue
        c[lid.f.predict(t[:3000], 1, 0.0, "strict")[0][1].removeprefix("__label__")] += len(t)
    return c


from functools import cache


@cache
def cell(d: Path, version: str, lang: str) -> tuple[str, str] | None:
    f = d / version / f"predictions_{lang}.jsonl"
    if not f.exists():
        return None
    think, ans = Counter(), Counter()
    for x in f.open():
        r = json.loads(x)
        t, sep, a = r["completion"].partition("</think>")
        for acc, c in [(think, shares(t))] + ([(ans, shares(a))] if sep else []):
            n = sum(c.values())
            for k, v in c.items():  # every completion counts once (a looping answer must not dominate)
                acc[k] += v / n

    def fmt(c: Counter) -> str:
        n = sum(c.values()) or 1
        parts = [] if lang in ("en", "de") else [f"{100 * c[GLOT[lang]] / n:.0f}"]
        parts += [f"en {100 * c['eng_Latn'] / n:.0f}"] + ([] if lang == "en" else [f"de {100 * c['deu_Latn'] / n:.0f}"])
        other = [(k, v) for k, v in c.most_common() if k not in (GLOT[lang], "eng_Latn", "deu_Latn")]
        if other and other[0][1] / n >= 0.05:
            parts.append(f"{other[0][0].split('_')[0]} {100 * other[0][1] / n:.0f}")
        return " / ".join(parts)
    return fmt(think), fmt(ans)


md = [__doc__.split("\n\n")[0].replace("\n", " "), "",
      "Cell: % of the characters in the test language (sw / uzn / hsb / dsb) / en / de [/ largest other label if >= 5%]; "
      "for de: en / de; for en: en.", ""]
for level in ["low", "medium"]:
    for key, version in VERSIONS.items():
        langs = LANGS if key == "native" else LANGS[1:]
        for part, idx in [("thinking (before </think>)", 0), ("answer (after </think>)", 1)]:
            md += [f"## PolyMath-{level}, {key} instruction: {part}", "",
                   "| run | " + " | ".join(langs) + " |", "|:--" * (len(langs) + 1) + "|"]
            for label, pat in RUNS.items():
                if label.startswith("TT") and key == "en":
                    continue
                d = Path(str(pat).format(level=level))
                cs = [cell(d, version, l) for l in langs]
                if all(c is None for c in cs):
                    continue
                md.append(f"| {label} | " + " | ".join(c[idx] if c else "-" for c in cs) + " |")
            md.append("")
        print(f"done {level} {key}", flush=True)
OUT.write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"-> {OUT}")
