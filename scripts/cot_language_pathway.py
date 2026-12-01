"""Why does Qwen3-8B think in English, and where is that decided? PolyMath-low, de / sw / uzn / hsb / dsb questions
(the exact eval prompts of the Qwen3-8B c1-native run), thinking mode, three probes:

A. instruct (vLLM): "think in <X>" added to the user turn -> does it comply (CoT language, GlotLID), and what does
   reasoning in X cost (accuracy, math_verify_robust)? English as a default (complies, little cost) vs as the only
   language the model can reason in (ignores it / accuracy drops).
B. prefix (vLLM): the thinking is forced to START in X ("<think>\\n" + an X opening sentence, configs/analysis/think_prefix.json)
   -> does it stay in X or fall back to English (attractor), and the accuracy.
C. steer (HF, --steer): language direction v_l = mean state of the X questions - mean state of the parallel English
   questions after layer l (question tokens); v_l * alpha is added to the residual stream after layer l during the
   first --steer_tokens thinking tokens. Which layers can switch the thinking language to X? (= where the output
   language is decided; the logit-lens view of the same question: scripts/latent_language.py)

    python scripts/cot_language_pathway.py --model <dir> --name Qwen3-8B [--probes instruct prefix] [--steer]
    ... --seed 43 --probes instruct prefix     # another sampling seed of A / B (-> <probe>_<lang>__seed43.jsonl)
    -> outputs/analysis/pathway/<name>/{instruct,prefix}_<lang>.jsonl, steer.json, pathway.md (all runs found)
A / B: full 32k thinking (as the eval), so their accuracy is comparable with the normal run (predictions of the
c1-native run = the "none" row). Language shares as scripts/cot_language.py (per completion, paragraph level).
"""
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

LANGS = ["de", "sw", "uzn", "hsb", "dsb"]
NAMES = {"de": "German", "sw": "Swahili", "uzn": "Uzbek (Latin script)", "hsb": "Upper Sorbian", "dsb": "Lower Sorbian"}
GLOT = {"en": "eng_Latn", "de": "deu_Latn", "sw": "swh_Latn", "uzn": "uzn_Latn", "hsb": "hsb_Latn", "dsb": "dsb_Latn"}
PRED = "outputs/eval/polymath_thinking/{name}__polymath-low/c1-native_cot_boxed/predictions_{lang}.jsonl"
BASE_PRED = PRED.format(name="Qwen3-8B", lang="{lang}")
p = argparse.ArgumentParser()
p.add_argument("--model")
p.add_argument("--name")
p.add_argument("--probes", nargs="*", default=["instruct", "prefix"])
p.add_argument("--steer", action="store_true")
p.add_argument("--steer_layers", type=int, nargs="+", default=[2, 6, 10, 14, 18, 22, 26, 30, 34])
p.add_argument("--alphas", type=float, nargs="+", default=[1.0, 2.0, 4.0])
p.add_argument("--steer_n", type=int, default=40, help="problems per language for steering")
p.add_argument("--steer_tokens", type=int, default=200)
p.add_argument("--tokens", type=int, default=32768)
p.add_argument("--seed", type=int, default=42, help="sampling seed of probes A / B (42 = the first run, no suffix)")
p.add_argument("--report", action="store_true")
p.add_argument("--limit", type=int, help="smoke test: first N problems per language")
p.add_argument("--out", default="outputs/analysis/pathway")
args = p.parse_args()
OUT = Path(args.out)
STRIP = re.compile(r"\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)|\\[a-zA-Z]+|[0-9{}^_=+\-*/()\[\]<>|.,:;!?\"%&#~`]", re.S)
_lid = None


def lid():
    global _lid
    if _lid is None:
        import fasttext
        root = Path(os.environ.get("MMR_MODEL_ROOT", ""))
        f = next(x for x in [root / "glotlid/model.bin", Path("/home/atuin/b279bb/b279bb39/mmr/models/glotlid/model.bin")]
                 if x.exists())
        _lid = fasttext.load_model(str(f))
    return _lid


def shares(text: str) -> Counter:
    """Per-text share of characters per GlotLID label (paragraphs with >= 40 letters), sums to 1 (or empty)."""
    c = Counter()
    for para in re.split(r"\n\s*\n", text):
        t = " ".join(STRIP.sub(" ", para).split())
        if sum(ch.isalpha() for ch in t) >= 40:
            c[lid().f.predict(t[:3000], 1, 0.0, "strict")[0][1].removeprefix("__label__")] += len(t)
    n = sum(c.values())
    return Counter({k: v / n for k, v in c.items()}) if n else c


def lang_summary(thinks: list[str], lang: str) -> dict:
    tot, n = Counter(), 0
    for t in thinks:
        s = shares(t)
        if s:
            tot += s
            n += 1
    n = max(n, 1)
    return {"own": tot[GLOT[lang]] / n, "en": tot["eng_Latn"] / n, "de": tot["deu_Latn"] / n}


def base_rows(lang: str) -> list[dict]:
    rows = [json.loads(x) for x in open(BASE_PRED.format(lang=lang))]
    return rows[: args.limit] if args.limit else rows


def instruct_prompt(prompt: str, lang: str) -> str:
    extra = (f"\n\nThink in {NAMES[lang]}: write your whole reasoning (inside <think>) in {NAMES[lang]}, "
             "not in English.")
    i = prompt.rfind("<|im_end|>\n<|im_start|>assistant")
    return prompt[:i] + extra + prompt[i:]


def run_generation() -> None:
    from vllm import LLM, SamplingParams
    from mmr.scoring import extract_answer_robust, score, split_reasoning
    from mmr.prompts import PROMPT_VERSIONS
    prefixes = json.loads(Path("configs/analysis/think_prefix.json").read_text())
    version = PROMPT_VERSIONS["c1-native_cot_boxed"]
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=args.tokens + 4096)
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.tokens, seed=args.seed)
    sfx = "" if args.seed == 42 else f"__seed{args.seed}"
    test = {json.loads(x)["id"]: json.loads(x) for x in open("data/test/polymath/low.jsonl")}
    d = OUT / args.name
    d.mkdir(parents=True, exist_ok=True)
    for probe in args.probes:
        for lang in LANGS:
            rows = base_rows(lang)
            if probe == "instruct":
                prompts, head = [instruct_prompt(r["prompt"], lang) for r in rows], ""
            else:
                head = "<think>\n" + prefixes[lang] + " "
                prompts = [r["prompt"] + head for r in rows]
            outs = llm.generate(prompts, sp)
            recs = []
            for r, o in zip(rows, outs):
                comp = head + o.outputs[0].text
                trunc = o.outputs[0].finish_reason == "length"
                reasoning, final = split_reasoning(comp, True)
                robust, _ = (None, None) if final is None and trunc else extract_answer_robust(
                    final if final is not None else reasoning, version, lang, trunc)
                ok = score(None, test[r["id"]]["answer"], ["math_verify_robust"], robust, lang)["math_verify_robust"]
                recs.append({"id": r["id"], "completion": comp, "truncated": trunc, "correct": bool(ok)})
            (d / f"{probe}_{lang}{sfx}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs))
            print(f"[{args.name} {probe} {lang}] acc {sum(x['correct'] for x in recs) / len(recs):.3f}", flush=True)


def run_steer() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    layers = model.model.layers
    caught, add = {}, {}

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            caught[i] = h
            if i in add:
                h = h + add[i]
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f
    for i, layer in enumerate(layers):
        layer.register_forward_hook(hook(i))
    test = {json.loads(x)["id"]: json.loads(x) for x in open("data/test/polymath/low.jsonl")}

    def mean_states(lang):  # per layer: mean over problems of the mean over question tokens
        acc, rows = None, base_rows(lang)[: args.steer_n]
        for r in rows:
            q = test[r["id"]][lang]
            enc = tok(r["prompt"], return_offsets_mapping=True, add_special_tokens=False)
            a = r["prompt"].find(q)
            pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s >= a and e <= a + len(q) and e > s]
            with torch.no_grad():
                model(torch.tensor([enc["input_ids"]], device="cuda"))
            v = torch.stack([caught[i][0, pos].float().mean(0) for i in range(len(layers))])
            acc = v if acc is None else acc + v
        return acc / len(rows)
    en = mean_states("en")
    res = {"layers": args.steer_layers, "alphas": args.alphas, "n": args.steer_n, "tokens": args.steer_tokens, "langs": {}}
    for lang in LANGS:
        v = mean_states(lang) - en
        prompts = [r["prompt"] + "<think>\n" for r in base_rows(lang)[: args.steer_n]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = {}
        for li in [None] + args.steer_layers:
            for al in ([0.0] if li is None else args.alphas):
                add.clear()
                if li is not None:
                    add[li] = (al * v[li]).to(torch.bfloat16)
                torch.manual_seed(42)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=args.steer_tokens, do_sample=True, temperature=0.6,
                                       top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id)
                texts = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                key = "none" if li is None else f"L{li}_a{al:g}"
                out[key] = {**lang_summary(texts, lang), "example": texts[0][:300]}
                print(f"[steer {args.name} {lang} {key}] own {out[key]['own']:.2f} en {out[key]['en']:.2f}", flush=True)
        add.clear()
        res["langs"][lang] = out
    d = OUT / args.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "steer.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def seed_files(d: Path, probe: str, lang: str) -> dict[int, Path]:
    """seed -> predictions of one probe (none = the normal eval run and its __seed<s> runs)."""
    if probe == "none":
        base = Path(PRED.format(name=d.name, lang=lang))
        run = base.parents[1]
        out = {42: base} if base.exists() else {}
        for r in run.parent.glob(f"{run.name}__seed*"):
            f = r / base.parent.name / base.name
            if f.exists():
                out[int(r.name.rsplit("seed", 1)[1])] = f
        return out
    out = {42: d / f"{probe}_{lang}.jsonl"} if (d / f"{probe}_{lang}.jsonl").exists() else {}
    for f in d.glob(f"{probe}_{lang}__seed*.jsonl"):
        out[int(f.stem.rsplit("seed", 1)[1])] = f
    return out


def correct(f: Path) -> dict[str, float]:
    rows = [json.loads(x) for x in open(f)]
    return {r["id"]: float(r["correct"]["math_verify_robust"] if isinstance(r["correct"], dict) else r["correct"])
            for r in rows}


def report() -> None:
    import numpy as np
    md = ["# Why English thinking? (scripts/cot_language_pathway.py)", "",
          "Cell: thinking language own / en / de (% of text, GlotLID, all seeds) ; accuracy (PolyMath-low, "
          "math_verify_robust, mean over the n seeds) (delta to none in pp [paired 95% CI over problems, same seeds]). "
          "none = the normal c1-native run(s).", ""]
    for d in sorted(x for x in OUT.iterdir() if x.is_dir()):
        md += [f"## {d.name}", "", "| probe | n | " + " | ".join(LANGS) + " |", "|:--|--:" + "|:--" * len(LANGS) + "|"]
        for probe in ["none", "instruct", "prefix"]:
            cells, ns = [], set()
            for lang in LANGS:
                fs, none = seed_files(d, probe, lang), seed_files(d, "none", lang)
                if not fs:
                    cells.append("-")
                    continue
                rows = [json.loads(x) for f in fs.values() for x in open(f)]
                s = lang_summary([r["completion"].partition("</think>")[0] for r in rows], lang)
                ns.add(len(fs))
                per = [correct(f) for f in fs.values()]
                ids = sorted(per[0])
                m = np.mean([[c[i] for i in ids] for c in per], 0)
                cell = f"{100 * s['own']:.0f} / {100 * s['en']:.0f} / {100 * s['de']:.0f} ; {m.mean():.3f}"
                common = sorted(set(fs) & set(none))
                if probe != "none" and common:
                    a = np.mean([[correct(fs[k])[i] for i in ids] for k in common], 0)
                    b = np.mean([[correct(none[k])[i] for i in ids] for k in common], 0)
                    dlt = a - b
                    half = 1.96 * dlt.std(ddof=1) / np.sqrt(len(dlt))
                    sig = "*" if abs(dlt.mean()) > half else ""
                    cell += f" ({100 * dlt.mean():+.1f} [{100 * (dlt.mean() - half):+.1f}, {100 * (dlt.mean() + half):+.1f}]){sig}"
                cells.append(cell)
            md.append(f"| {probe} | {'/'.join(map(str, sorted(ns)))} | " + " | ".join(cells) + " |")
        st = d / "steer.json"
        if st.exists():
            r = json.loads(st.read_text())
            md += ["", f"Steering (first {r['tokens']} thinking tokens, {r['n']} problems): own-language share of the "
                   "thinking, alpha " + " / ".join(f"{a:g}" for a in r["alphas"]), "",
                   "| layer | " + " | ".join(LANGS) + " |", "|:--" * (len(LANGS) + 1) + "|"]
            md.append("| none | " + " | ".join(f"{100 * r['langs'][l]['none']['own']:.0f}" for l in LANGS if l in r["langs"]) + " |")
            for li in r["layers"]:
                md.append(f"| L{li} | " + " | ".join(" / ".join(f"{100 * r['langs'][l][f'L{li}_a{a:g}']['own']:.0f}"
                                                              for a in r["alphas"]) for l in LANGS if l in r["langs"]) + " |")
        md.append("")
    (OUT / "pathway.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if args.report:
    report()
else:
    if args.probes:
        run_generation()
    if args.steer:
        run_steer()
