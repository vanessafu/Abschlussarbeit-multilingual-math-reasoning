"""What language is a model "thinking" in INSIDE (not what it writes): PolyMath questions in en / de / sw / uzn / hsb /
dsb, the exact eval prompts (c1-native_cot_boxed, chat template, thinking mode: predictions_<lang>.jsonl of the
Qwen3-8B run), every decoder layer of the model:

1. logit lens (Wendler et al. 2024): the residual stream after layer l -> final norm -> lm_head, at every token of the
   question; mean probability mass on English / German / test-language word tokens (token sets below). Middle layers
   with English mass for a non-English question = an English-centric latent space.
2. first thinking token: the same at the last position of prompt + "<think>\\n" (where the model decides how the
   thinking starts): from which layer on is English (or the test language) predicted?
3. alignment: mean-pooled question states per layer, mean-centred per language; top-1 retrieval of the parallel
   English (and German) question among all 250 (low + medium) and the mean cosine to it. Where do X and en meet?

4. (main, robust) logit lens with PER-QUESTION token sets: mass on the tokens of the parallel English (German)
   question vs on the tokens only the question itself has -> no corpus token sets needed for low-resource languages.
5. (main, robust) general-domain alignment: ~1000 parallel sentences per pair (FLORES dev sw / uzn - en, Sorbian MT
   dev hsb / dsb - en / de, de - en), behind a fixed "<|im_start|>user\n" prefix (the first token is an attention sink),
   mean-pooled; top-1 retrieval among all n and the margin (parallel cosine - mean of the 10 nearest non-parallel).
   Metrics 1 and 3 are an appendix: 1 depends on weak corpus token sets, 3 saturates (250 candidates).

Token sets: word-initial tokens (leading space, alphabetic, >= 3 letters) from monolingual text (MT training data: en = the GPT English side
+ FLORES-style en, de / hsb / dsb = the Sorbian corpora, sw / uzn = the v1 corpora); a token belongs to L if its
frequency in L is >= --min_freq and >= --ratio x its frequency in every other language (hsb / dsb are not compared
with each other). Sizes and examples are written to <out>/token_sets.json.

    python scripts/latent_language.py --model Qwen3-8B=<dir> [--model v3=<dir> ...]   # GPU, ~10 min per model
    python scripts/latent_language.py --report                                       # tables + plots of all done
    -> outputs/analysis/latent/<label>.json, latent_language.md, *.png
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

LANGS = ["en", "de", "sw", "uzn", "hsb", "dsb"]
SIB = {"hsb": "dsb", "dsb": "hsb"}
PRED = "outputs/eval/polymath_thinking/Qwen3-8B__polymath-{level}/c1-native_cot_boxed/predictions_{lang}.jsonl"
p = argparse.ArgumentParser()
p.add_argument("--model", action="append", default=[], help="label=model dir (repeatable)")
p.add_argument("--levels", nargs="+", default=["low", "medium"])
p.add_argument("--out", default="outputs/analysis/latent")
p.add_argument("--n_corpus", type=int, default=20000)
p.add_argument("--min_freq", type=float, default=2e-5)
p.add_argument("--ratio", type=float, default=10.0)
p.add_argument("--align_n", type=int, default=1000, help="general-domain parallel sentences per pair")
p.add_argument("--report", action="store_true")
p.add_argument("--limit", type=int, help="smoke test: first N problems per level")
args = p.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def corpora() -> dict[str, list[str]]:
    rng = random.Random(0)

    def col(path, c):
        with open(path, newline="", encoding="utf-8") as f:
            return [r[c] for r in csv.DictReader(f) if r.get(c, "").strip()]

    def jcol(path, c):
        return [json.loads(x)[c] for x in open(path)]
    c = {"en": col("data/train/MT/sorbian/train_de-hsb_2026.en.csv", "en") + jcol("data/train/MT/v1/swh_Latn.jsonl", "tgt"),
         "de": col("data/train/MT/sorbian/train_de-hsb_2026.csv", "de") + col("data/train/MT/sorbian/train_de-dsb_2026.csv", "de"),
         "sw": jcol("data/train/MT/v1/swh_Latn.jsonl", "src"), "uzn": jcol("data/train/MT/v1/uzn_Latn.jsonl", "src"),
         "hsb": col("data/train/MT/sorbian/train_de-hsb_2026.csv", "hsb"),
         "dsb": col("data/train/MT/sorbian/train_de-dsb_2026.csv", "dsb")}
    return {l: rng.sample(v, min(args.n_corpus, len(v))) for l, v in c.items()}


def token_sets(tok) -> dict[str, list[int]]:
    f = OUT / "token_sets.json"
    if f.exists():
        return {l: v["ids"] for l, v in json.loads(f.read_text()).items()}
    freq = {}
    for l, texts in corpora().items():
        cnt = Counter(t for s in texts for t in tok(s, add_special_tokens=False)["input_ids"])
        n = sum(cnt.values())
        freq[l] = {t: c / n for t, c in cnt.items()}
    word = {t for l in freq for t in freq[l]  # word-initial tokens only (" the"), no word pieces ("ing")
            if (d := tok.decode([t])).startswith(" ") and (w := d.strip()).isalpha() and len(w) >= 3}
    sets = {}
    for l in LANGS:
        others = [o for o in LANGS if o != l and o != SIB.get(l)]
        sets[l] = sorted(t for t in word if freq[l].get(t, 0) >= args.min_freq
                         and all(freq[l][t] >= args.ratio * freq[o].get(t, 0) for o in others))
    f.write_text(json.dumps({l: {"n": len(v), "examples": [tok.decode([t]) for t in v[:40]], "ids": v}
                             for l, v in sets.items()}, ensure_ascii=False, indent=1))
    return sets


def prompts() -> dict[str, list[dict]]:
    """lang -> [{"prompt", "question"}] in a fixed problem order (low then medium), parallel across languages."""
    out = {}
    for l in LANGS:
        rows = []
        for level in args.levels:
            test = {json.loads(x)["id"]: json.loads(x) for x in open(f"data/test/polymath/{level}.jsonl")}
            for k, x in enumerate(open(PRED.format(level=level, lang=l))):
                if args.limit and k >= args.limit:
                    break
                r = json.loads(x)
                rows.append({"id": f"{level}-{r['id']}", "prompt": r["prompt"], "question": test[r["id"]][l]})
        out[l] = rows
    ids = [r["id"] for r in out["en"]]
    assert all([r["id"] for r in out[l]] == ids for l in LANGS), "prompts not parallel"
    return out


def run_model(label: str, path: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    sets = token_sets(tok)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    layers, norm, head = model.model.layers, model.model.norm, model.lm_head
    n_layers = len(layers)
    caught = {}

    def hook(i):
        def f(_m, _inp, out):
            caught[i] = out[0] if isinstance(out, tuple) else out
        return f
    for i, layer in enumerate(layers):
        layer.register_forward_hook(hook(i))
    def variants(ids):  # " the" -> also "the", "The", " The" (the first thinking token has no leading space: "Okay")
        out = set(ids)
        for t in ids:
            w = tok.decode([t]).strip()
            for v in {w, w.capitalize(), " " + w.capitalize()}:
                e = tok(v, add_special_tokens=False)["input_ids"]
                if len(e) == 1:
                    out.add(e[0])
        return sorted(out)
    V = head.weight.shape[0]
    M = torch.zeros(V, len(LANGS), device="cuda")   # question tokens: word-initial sets
    MT = torch.zeros(V, len(LANGS), device="cuda")  # first thinking token: + no-space / capitalized forms
    for j, l in enumerate(LANGS):
        M[sets[l], j] = 1.0
        MT[variants(sets[l]), j] = 1.0
    MT[MT.sum(1) > 1] = 0.0  # a form shared by two languages counts for none

    def lens(h):  # [pos, d] -> [layers?] mass per language [pos, langs]
        return torch.softmax(head(norm(h)).float(), -1) @ M

    def content_ids(text):  # token ids of a text that carry letters (no numbers / punctuation / 1-letter pieces)
        return {t for t in tok(text, add_special_tokens=False)["input_ids"]
                if sum(c.isalpha() for c in tok.decode([t])) >= 2}

    res = {"label": label, "path": path, "n_layers": n_layers, "langs": LANGS, "q_mass": {}, "think_mass": {},
           "think_top": {}, "pq_mass": {}}
    pooled = {}
    data = prompts()
    for l in LANGS:
        qm, tm, tops, pool, pqm = [], [], [], [], []
        for k, r in enumerate(data[l]):
            # per-question token sets (robust to tokenization): tokens of THIS question vs of its parallel en / de question,
            # each minus the tokens the other one also has (names, shared words)
            own_ids = content_ids(r["question"])
            en_ids = content_ids(data["en"][k]["question"]) - own_ids
            de_ids = content_ids(data["de"][k]["question"]) - own_ids - en_ids if l != "de" else set()
            own_only = own_ids - content_ids(data["en"][k]["question"])
            PQ = torch.zeros(V, 3, device="cuda")
            for j, ids_ in enumerate([en_ids, de_ids, own_only]):
                if ids_:
                    PQ[sorted(ids_), j] = 1.0
            text = r["prompt"] + "<think>\n"
            enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            a = r["prompt"].find(r["question"])
            b = a + len(r["question"])
            qpos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s >= a and e <= b and e > s]
            ids = torch.tensor([enc["input_ids"]], device="cuda")
            with torch.no_grad():
                model(ids)
                q_l, t_l, p_l, top_l, pq_l = [], [], [], [], []
                for i in range(n_layers):
                    h = caught[i][0]
                    probs = torch.softmax(head(norm(h[qpos])).float(), -1)
                    q_l.append((probs @ M).mean(0).cpu().numpy())
                    pq_l.append((probs @ PQ).mean(0).cpu().numpy())
                    lt = head(norm(h[-1:])).float()
                    t_l.append((torch.softmax(lt, -1) @ MT)[0].cpu().numpy())
                    top_l.append(tok.decode([int(lt.argmax())]))  # top-1 per layer: the decision path
                    p_l.append(h[qpos].float().mean(0).cpu().numpy().astype(np.float16))
            qm.append(q_l), tm.append(t_l), tops.append(top_l), pool.append(p_l), pqm.append(pq_l)
        res["q_mass"][l] = np.mean(qm, 0).tolist()          # layers x langs
        res["think_mass"][l] = np.mean(tm, 0).tolist()
        res["pq_mass"][l] = np.mean(pqm, 0).tolist()        # layers x [parallel en, parallel de, own-only] tokens
        res["think_top"][l] = [Counter(t[i] for t in tops).most_common(3) for i in range(n_layers)]
        pooled[l] = np.stack(pool, 1).astype(np.float32)     # layers x problems x d
        print(f"[{label}] {l}: question en mass (mid layer) {res['q_mass'][l][n_layers // 2][0]:.3f}", flush=True)
    res["align"] = {}
    for l in LANGS:
        for ref in ["en", "de"]:
            if l == ref:
                continue
            acc, cos = [], []
            for i in range(n_layers):
                x = pooled[l][i] - pooled[l][i].mean(0)
                y = pooled[ref][i] - pooled[ref][i].mean(0)
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                y /= np.linalg.norm(y, axis=1, keepdims=True)
                s = x @ y.T
                acc.append(float((s.argmax(1) == np.arange(len(s))).mean()))
                cos.append(float(np.diag(s).mean()))
            res["align"][f"{l}-{ref}"] = {"retrieval": acc, "cos": cos}
    res["align_gen"] = general_alignment(tok, model, caught, n_layers)
    (OUT / f"{label}.json").write_text(json.dumps(res, ensure_ascii=False))
    print(f"-> {OUT / f'{label}.json'}")


def parallel_corpora(n: int) -> dict[str, tuple[list[str], list[str]]]:
    """pair -> (X sentences, parallel ref sentences): FLORES dev (sw / uzn - en) and the Sorbian MT dev sets
    (hsb / dsb - en (GPT) / de, de - en), the first n each: general domain, n candidates for retrieval."""
    def jl(f):
        return [json.loads(x) for x in open(f)][:n]
    sw, uz = jl("data/dev/MT/flores_v1/swh_Latn.jsonl"), jl("data/dev/MT/flores_v1/uzn_Latn.jsonl")
    hsb, dsb = jl("data/dev/MT/de-hsb_mt_dev.en.jsonl"), jl("data/dev/MT/de-dsb_mt_dev.en.jsonl")
    return {"sw-en": ([r["src"] for r in sw], [r["tgt"] for r in sw]),
            "uzn-en": ([r["src"] for r in uz], [r["tgt"] for r in uz]),
            "hsb-en": ([r["hsb"] for r in hsb], [r["en"] for r in hsb]),
            "hsb-de": ([r["hsb"] for r in hsb], [r["de"] for r in hsb]),
            "dsb-en": ([r["dsb"] for r in dsb], [r["en"] for r in dsb]),
            "dsb-de": ([r["dsb"] for r in dsb], [r["de"] for r in dsb]),
            "de-en": ([r["de"] for r in hsb], [r["en"] for r in hsb])}


def general_alignment(tok, model, caught, n_layers, bs: int = 32) -> dict:
    """Per layer: top-1 retrieval of the parallel sentence among all n, centred cosine of the parallel pair, and the
    margin = parallel cosine - mean cosine to the 10 nearest non-parallel candidates (does not saturate like top-1)."""
    import torch
    tok.padding_side = "right"
    cache = {}

    prefix = "<|im_start|>user\n"  # fixed context: the first token is an attention sink with huge activations
    n_pre = len(tok(prefix, add_special_tokens=False)["input_ids"])

    def encode(texts):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok([prefix + t for t in texts[i:i + bs]], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            with torch.no_grad():
                model(**enc)
            m = enc["attention_mask"].clone()
            m[:, :n_pre] = 0  # pool over the sentence tokens only
            m = m.unsqueeze(-1).float()
            out.append(torch.stack([((caught[l].float() * m).sum(1) / m.sum(1)).cpu() for l in range(n_layers)], 1))
        return torch.cat(out).numpy()  # n x layers x d

    res = {}
    for pair, (xs, ys) in parallel_corpora(args.align_n).items():
        X = cache.setdefault(tuple(xs), encode(xs))
        Y = cache.setdefault(tuple(ys), encode(ys))
        acc, cos, margin = [], [], []
        for l in range(n_layers):
            x, y = X[:, l] - X[:, l].mean(0), Y[:, l] - Y[:, l].mean(0)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            y /= np.linalg.norm(y, axis=1, keepdims=True)
            sim = x @ y.T
            diag = np.diag(sim).copy()
            np.fill_diagonal(sim, -np.inf)
            top = np.sort(sim, 1)[:, -10:]
            acc.append(float((diag > sim.max(1)).mean()))
            cos.append(float(diag.mean()))
            margin.append(float((diag - top.mean(1)).mean()))
        res[pair] = {"n": len(xs), "retrieval": acc, "cos": cos, "margin": margin}
        print(f"  {pair}: retrieval L18 {acc[18]:.3f} margin L18 {margin[18]:.3f}", flush=True)
    return res


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json")) if f.name != "token_sets.json"]
    sets = json.loads((OUT / "token_sets.json").read_text())
    md = ["# Latent language (scripts/latent_language.py)", "",
          "Main metrics: (1) logit lens with PER-QUESTION token sets (tokens of the parallel English / German question "
          "vs tokens only in the question itself), (2) general-domain alignment on ~1000 parallel sentences per pair "
          "(top-1 retrieval among all, and the margin = parallel cosine - mean cosine to the 10 nearest non-parallel "
          "candidates). Appendix: corpus token sets (weak for sw / uzn / hsb / dsb: "
          + ", ".join(f"{l} {v['n']}" for l, v in sets.items()) + ") and PolyMath-question retrieval (250, saturates).", ""]
    pairs = ["sw-en", "uzn-en", "hsb-en", "dsb-en", "hsb-de", "dsb-de", "de-en"]
    for r in runs:
        n = r["n_layers"]
        show = sorted({0, 4, 8, 12, 16, 20, 24, 27, 30, 32, 34, n - 1})
        hdr = ["| | " + " | ".join(f"L{i}" for i in show) + " |", "|:--" * (len(show) + 1) + "|"]
        md += [f"## {r['label']}", ""]
        if "pq_mass" in r:
            md += ["### Logit lens, per-question token sets: parallel-English / parallel-German / own-only tokens", ""] + hdr
            for l in LANGS[1:]:
                m = r["pq_mass"][l]
                md.append(f"| {l} | " + " | ".join(f"{m[i][0]:.3f}/{m[i][1]:.3f}/{m[i][2]:.3f}" for i in show) + " |")
        if "align_gen" in r:
            md += ["", "### General-domain alignment: retrieval@1 (among n) ; margin", ""] + hdr
            for pr in pairs:
                a = r["align_gen"][pr]
                md.append(f"| {pr} (n={a['n']}) | " + " | ".join(f"{a['retrieval'][i]:.2f} ; {a['margin'][i]:.3f}" for i in show) + " |")
        md += ["", "### First thinking token (after <think>\\n): mass en / de / own; most frequent top-1 token", ""] + hdr
        for l in LANGS:
            m, own = r["think_mass"][l], LANGS.index(l)
            md.append(f"| {l} | " + " | ".join(f"{m[i][0]:.2f}/{m[i][1]:.2f}/{m[i][own]:.2f}" for i in show) + " |")
        for l in LANGS:
            md.append(f"| {l} top-1 | " + " | ".join(repr(r["think_top"][l][i][0][0]) for i in show) + " |")
        md += ["", "### Appendix: corpus token sets on the question tokens (en / de / own) ; PolyMath retrieval X -> en", ""] + hdr
        for l in LANGS:
            m, own = r["q_mass"][l], LANGS.index(l)
            md.append(f"| {l} | " + " | ".join(f"{m[i][0]:.2f}/{m[i][1]:.2f}/{m[i][own]:.2f}" for i in show) + " |")
        for l in LANGS[1:]:
            a = r["align"][f"{l}-en"]["retrieval"]
            md.append(f"| {l} -> en (250) | " + " | ".join(f"{a[i]:.2f}" for i in show) + " |")
        md.append("")
    runs_g = [r for r in runs if "align_gen" in r]
    if runs_g:
        fig, ax = plt.subplots(3, 4, figsize=(18, 11), sharex=True)
        for j, l in enumerate(["sw", "uzn", "hsb", "dsb"]):
            for r in runs_g:
                ax[0, j].plot(np.array(r["pq_mass"][l])[:, 0], label=r["label"])
                ax[1, j].plot(r["align_gen"][f"{l}-en"]["margin"], label=r["label"])
                ax[2, j].plot(r["align_gen"][f"{l}-en"]["retrieval"], label=r["label"])
            ax[0, j].set_title(f"{l}: logit lens, parallel-English tokens")
            ax[1, j].set_title(f"{l}-en: alignment margin (general domain)")
            ax[2, j].set_title(f"{l}-en: retrieval@1 among ~1000")
            ax[2, j].set_xlabel("layer")
        ax[1, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "latent_language.png", dpi=120)
    (OUT / "latent_language.md").write_text("\n".join(md) + "\n")
    print(f"-> {OUT / 'latent_language.md'}" + (f", {OUT / 'latent_language.png'}" if runs_g else ""))


if args.report:
    report()
for m in args.model:
    label, path = m.split("=", 1)
    run_model(label, path)
