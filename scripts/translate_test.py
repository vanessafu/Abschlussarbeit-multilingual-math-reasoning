"""Translate-test for PolyMath: the de / sw / uzn / hsb / dsb problems are translated by an MT system first, then
Qwen3-8B solves the translation in thinking mode (scripts/eval_translate_test.sh, prompt c1-native_cot_boxed with
the translation's language, mmr.evaluate data.question_lang).

    python scripts/translate_test.py --translator nllb             # NLLB-200 3.3B (HF, beam 4), -> English
    python scripts/translate_test.py --translator qwen --name qwen3-8b                       # Qwen3-8B itself
    python scripts/translate_test.py --translator qwen --name mt_v3_8b_outer \\
        --model $MMR_DATA_ROOT/checkpoints/mt_v3_8b_outer/Qwen3-8B-mt_v3_8b_outer
    python scripts/translate_test.py --translator qwen --name mt_v3_8b_outer-pivot --pivot --model ...  # hsb/dsb -> de
-> data/test/polymath_tt/<name>/{low,medium}.jsonl   as data/test/polymath/*.jsonl (en kept, the other columns
                                                     replaced by their translations)
   data/test/polymath_tt/<name>/question_lang.json   {test lang: language of the translation} (mmr.evaluate)
   data/test/polymath_tt/<name>/{low,medium}.meta.jsonl   source, translation, flags per (problem, language)

Target: English for every language; --pivot: the directions the MT LoRA was trained on (sw / uzn -> en,
hsb / dsb -> de; de stays German = the original). The en column is never translated.
qwen: zero-shot chat MT prompt of the MT LoRA training / dev (mmr.prompts.mt_zeroshot_messages, non-thinking,
greedy) on the whole problem, plus "Keep all numbers, mathematical expressions and LaTeX unchanged." (as the
replay translation, scripts/generate_replay.py).
nllb: NLLB-200 has no Upper / Lower Sorbian, so hsb is fed as Czech (ces_Latn) and dsb as Polish (pol_Latn), the
closest supported languages (flagged as a proxy in the results). NLLB is a sentence-level model and garbles LaTeX:
math spans ($...$, $$...$$, \\(...\\), \\[...\\]) are replaced by placeholders X0, X1, ... and put back after
translation, the text is split into lines and sentences. meta: lost_math = placeholders missing in the output
(those formulas are appended at the end, so no number is silently lost); qwen: formulas not in the output
verbatim (whitespace ignored), e.g. also $\\triangle ABC$ -> "triangle ABC".
"""
import argparse
import json
import os
import re
from pathlib import Path

from mmr.utils import read_jsonl, write_jsonl

LANGS = ["de", "sw", "uzn", "hsb", "dsb"]
NAMES = {"en": "English", "de": "German", "sw": "Swahili", "uzn": "Northern Uzbek", "hsb": "Upper Sorbian",
         "dsb": "Lower Sorbian"}
NLLB = {"en": "eng_Latn", "de": "deu_Latn", "sw": "swh_Latn", "uzn": "uzn_Latn", "hsb": "ces_Latn", "dsb": "pol_Latn"}
PIVOT = {"de": "de", "sw": "en", "uzn": "en", "hsb": "de", "dsb": "de"}
KEEP = "Keep all numbers, mathematical expressions and LaTeX unchanged."
MATH = re.compile(r"\$\$.+?\$\$|\$.+?\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)

p = argparse.ArgumentParser()
p.add_argument("--translator", choices=["nllb", "qwen"], required=True)
p.add_argument("--name", help="output folder (default: nllb-200-3.3B / the model's folder name)")
p.add_argument("--model", help="default: $MMR_MODEL_ROOT/nllb-200-3.3B or Qwen3-8B")
p.add_argument("--pivot", action="store_true", help="hsb / dsb -> German, de untouched (MT LoRA directions)")
p.add_argument("--levels", nargs="*", default=["low", "medium"])
p.add_argument("--src_dir", default="data/test/polymath")
p.add_argument("--out_dir", default="data/test/polymath_tt")
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--limit", type=int, help="smoke test: first N problems per level")
args = p.parse_args()
root = os.environ.get("MMR_MODEL_ROOT", "/home/atuin/b279bb/b279bb39/mmr/models")  # scripts/env.sh
model = args.model or f"{root}/{'nllb-200-3.3B' if args.translator == 'nllb' else 'Qwen3-8B'}"
name = args.name or Path(model).name
tgt = {l: (PIVOT[l] if args.pivot else "en") for l in LANGS}
todo_langs = [l for l in LANGS if tgt[l] != l]  # --pivot: de -> de is the original text


def is_math(span: str) -> bool:
    """$...$ between two prices ("$2 per egg and $3") is text: a single-$ span with two words and no LaTeX command
    is not math (PolyMath-low has currency signs, no LaTeX)."""
    if not span.startswith("$") or span.startswith("$$"):
        return True
    return "\\" in span or not re.search(r"[^\W\d_]{2,}\s+[^\W\d_]{2,}", span)


def protect(text: str) -> tuple[str, list[str]]:
    spans = []

    def sub(m):
        if not is_math(m.group(0)):
            return m.group(0)
        spans.append(m.group(0))
        return f"X{len(spans) - 1}"
    return MATH.sub(sub, text), spans


def restore(text: str, spans: list[str]) -> tuple[str, int]:
    seen = set()

    def sub(m):
        i = int(m.group(1))
        if i < len(spans):
            seen.add(i)
            return spans[i]
        return m.group(0)
    out = re.sub(r"[Xx](\d+)", sub, text)  # NLLB sometimes lowercases the placeholder
    lost = [s for i, s in enumerate(spans) if i not in seen]
    return (out + (" " + " ".join(lost) if lost else "")), len(lost)


def segments(text: str) -> list[list[str]]:
    """lines -> sentences (empty lines kept as empty lists)."""
    return [[s for s in re.split(r"(?<=[.!?;:])\s+", line.strip()) if s] for line in text.split("\n")]


def nllb_translate(jobs: list[tuple[str, str, str]]) -> list[dict]:
    """jobs: (text, NLLB src code, NLLB tgt code) -> [{"text", "lost_math", "n_math", "truncated"}]."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    nmt = AutoModelForSeq2SeqLM.from_pretrained(model, dtype=torch.bfloat16).cuda().eval()
    prepared = []  # per job: (spans, [[sentence index ...] per line])
    sents = []     # (sentence, src, tgt)
    for text, src, t in jobs:
        masked, spans = protect(text)
        lines = []
        for line in segments(masked):
            lines.append([len(sents) + i for i in range(len(line))])
            sents += [(s, src, t) for s in line]
        prepared.append((spans, lines))
    out = [None] * len(sents)
    order = sorted(range(len(sents)), key=lambda i: (sents[i][1], sents[i][2], len(sents[i][0])))
    trunc = set()
    for b in range(0, len(order), args.batch_size):
        idx = order[b: b + args.batch_size]
        groups = {}
        for i in idx:
            groups.setdefault((sents[i][1], sents[i][2]), []).append(i)
        for (src, t), ids in groups.items():
            tok.src_lang = src
            enc = tok([sents[i][0] for i in ids], return_tensors="pt", padding=True, truncation=True,
                      max_length=512).to("cuda")
            with torch.no_grad():
                gen = nmt.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(t),
                                   num_beams=4, max_new_tokens=512)
            for i, g, txt in zip(ids, gen, tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = txt.strip()
                if len(g) >= 512:
                    trunc.add(i)
    res = []
    for spans, lines in prepared:
        text = "\n".join(" ".join(out[i] for i in line) for line in lines)
        text, lost = restore(text, spans)
        res.append({"text": text, "lost_math": lost, "n_math": len(spans),
                    "truncated": any(i in trunc for line in lines for i in line)})
    return res


def qwen_translate(jobs: list[tuple[str, str, str]]) -> list[dict]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from mmr.prompts import chat, mt_zeroshot_messages

    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, dtype="bfloat16", seed=42, max_model_len=8192, gpu_memory_utilization=0.9)
    prompts = []
    for text, src, t in jobs:
        msgs = mt_zeroshot_messages(text, NAMES[src], NAMES[t])
        msgs[1]["content"] = msgs[1]["content"].replace("Reply with the translation only.",
                                                        f"{KEEP} Reply with the translation only.")
        prompts.append(chat(msgs, tok, enable_thinking=False))
    gens = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4096))
    res = []
    for (text, _, _), g in zip(jobs, gens):
        o = g.outputs[0]
        spans = protect(text)[1]
        flat = re.sub(r"\s+", "", o.text)  # "$(a+c)$" -> "$(a + c)$" is not a lost formula
        res.append({"text": o.text.strip(), "lost_math": sum(re.sub(r"\s+", "", x) not in flat for x in spans),
                    "n_math": len(spans),
                    "truncated": o.finish_reason == "length"})
    return res


data = {lv: read_jsonl(f"{args.src_dir}/{lv}.jsonl")[: args.limit] for lv in args.levels}
jobs, keys = [], []
for lv, rows in data.items():
    for r in rows:
        for l in todo_langs:
            jobs.append((r[l], l, tgt[l]))
            keys.append((lv, r["id"], l))
print(f"{args.translator} {model}: {len(jobs)} problems ({', '.join(f'{l}->{tgt[l]}' for l in todo_langs)})")
if args.translator == "nllb":
    results = nllb_translate([(t, NLLB[s], NLLB[g]) for t, s, g in jobs])
else:
    results = qwen_translate(jobs)

out = Path(args.out_dir) / name
by_key = dict(zip(keys, results))
for lv, rows in data.items():
    new, meta = [], []
    for r in rows:
        r2 = {k: v for k, v in r.items() if k in ["id", "en", "answer"] + LANGS}
        for l in todo_langs:
            res = by_key[(lv, r["id"], l)]
            r2[l] = res["text"]
            meta.append({"id": r["id"], "lang": l, "tgt": tgt[l], "src": r[l], **res})
        new.append(r2)
    write_jsonl(new, out / f"{lv}.jsonl")
    write_jsonl(meta, out / f"{lv}.meta.jsonl")
    for l in todo_langs:
        m = [x for x in meta if x["lang"] == l]
        print(f"{lv} {l}->{tgt[l]}: truncated {sum(x['truncated'] for x in m)}, empty {sum(not x['text'] for x in m)}, "
              f"formulas lost {sum(x['lost_math'] for x in m)} / {sum(x['n_math'] for x in m)}")
(out / "question_lang.json").write_text(json.dumps(tgt | {"translator": args.translator, "model": model,
                                                          "proxy_src": {"hsb": "ces_Latn", "dsb": "pol_Latn"}
                                                          if args.translator == "nllb" else None}, indent=2))
print(f"-> {out}")
