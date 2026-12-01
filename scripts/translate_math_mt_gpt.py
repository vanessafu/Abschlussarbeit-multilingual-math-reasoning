"""Math-domain MT data (QAlign stage I style): English math questions (GSM8K train + MATH train levels 2-5, the
sources of scripts/prepare_mr_data.py, decontaminated against PolyMath / MGSM) translated INTO sw / uzn / hsb / dsb by
an OpenAI model (Batch API), then trained as X -> en (synthetic source, original English target: back-translation),
configs/train_mt_math_8b_outer.yaml. Question: does the DOMAIN of the MT data matter (vs the general-domain MT of
configs/train_mt_v3en_8b_outer.yaml, all -> en as well)?

Run on the LOGIN node; OPENAI_API_KEY from ~/.config/openai/env. One command at a time:
    python scripts/translate_math_mt_gpt.py prepare     # sample questions, requests, token / cost estimate (no API call)
    python scripts/translate_math_mt_gpt.py test        # 1 small chunk per language, normal API (< $0.01)
    python scripts/translate_math_mt_gpt.py submit      # Batch API (costs money)
    python scripts/translate_math_mt_gpt.py status
    python scripts/translate_math_mt_gpt.py collect     # -> cache; check failed.jsonl
    python scripts/translate_math_mt_gpt.py accept      # take the non-empty failed ones (after reading them)
    python scripts/translate_math_mt_gpt.py submit --missing   # only after every batch is collected
    python scripts/translate_math_mt_gpt.py write       # -> data/train/MT/math/<lang>.jsonl {"id", "src", "tgt"}
    python scripts/translate_math_mt_gpt.py cancel --batch <id> ...

The same --n questions (seed 0) for every language (parallel). Checks per translation: non-empty, the digits and the
LaTeX ($ ... $ count) of the English question kept; a 2nd mismatch is accepted (accept). State in $OUT_DIR
(default data/train/MT/math/gpt/): questions.jsonl, requests.jsonl, batches.json, cache.jsonl, failed.jsonl.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

LANGS = {"sw": "Swahili", "uzn": "Northern Uzbek (Latin script)", "hsb": "Upper Sorbian", "dsb": "Lower Sorbian"}
SYSTEM = ("You are a professional translator of school and competition mathematics. Translate each English math "
          "problem into {lang}. Keep every number, variable, unit symbol and every LaTeX expression ($...$, \\(...\\), "
          "\\frac, ...) exactly as it is; translate only the natural-language text, naturally and faithfully, without "
          "solving, explaining, adding or omitting anything. Return every index exactly once.")
SCHEMA = {"name": "translations", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["translations"],
    "properties": {"translations": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["i", "text"],
        "properties": {"i": {"type": "integer"}, "text": {"type": "string"}}}}}}}
PRICE = {"gpt-4.1-mini": (0.20, 0.80), "gpt-4.1": (1.00, 4.00), "gpt-5-mini": (0.125, 1.00)}  # batch, USD / 1M

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["prepare", "test", "submit", "status", "collect", "accept", "cancel", "write"])
p.add_argument("--model", default="gpt-4.1-mini")
p.add_argument("--n", type=int, default=10000, help="English questions (each into every language)")
p.add_argument("--max_chars", type=int, default=600, help="skip longer questions (cost; PolyMath-low-like length)")
p.add_argument("--chunk", type=int, default=20)
p.add_argument("--max_requests", type=int, default=400)
p.add_argument("--missing", action="store_true")
p.add_argument("--batch", nargs="+")
p.add_argument("--out_dir", default=os.environ.get("OUT_DIR", "data/train/MT/math/gpt"))
args = p.parse_args()
OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
Q, REQ, BATCHES, CACHE, FAILED = (OUT / f for f in ["questions.jsonl", "requests.jsonl", "batches.json", "cache.jsonl",
                                                     "failed.jsonl"])


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()] if path.exists() else []


def questions() -> list[dict]:
    if Q.exists():
        return jl(Q)
    import pandas as pd
    from huggingface_hub import hf_hub_download

    def ngrams(s, n=13):
        w = re.sub(r"[^\w]+", " ", s.lower()).split()
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    test = set()
    for f in ["data/test/polymath/low.jsonl", "data/test/polymath/medium.jsonl", "data/test/mgsm/mgsm.jsonl"]:
        for x in open(f):
            test |= ngrams(json.loads(x)["en"])
    rows = []
    gsm = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
    rows += [{"source": "gsm8k", "en": q.strip()} for q in gsm["question"]]
    for subj in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus"]:
        df = pd.read_parquet(hf_hub_download("EleutherAI/hendrycks_math", f"{subj}/train-00000-of-00001.parquet",
                                             repo_type="dataset"))
        rows += [{"source": f"math/{subj}", "en": q.strip()} for q, lv in zip(df["problem"], df["level"])
                 if lv.split()[-1].isdigit() and int(lv.split()[-1]) >= 2]
    clean = [r for r in rows if len(r["en"]) <= args.max_chars and not ngrams(r["en"]) & test]
    print(f"{len(rows)} questions, {len(clean)} after length / 13-gram decontamination")
    pick = random.Random(0).sample(clean, min(args.n, len(clean)))
    out = [{"id": f"mathmt-{i}", **r} for i, r in enumerate(pick)]
    Q.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    return out


def chunks() -> list[tuple[str, str, list[dict]]]:
    qs = questions()
    return [(f"{l}-c{k:05d}", l, qs[i:i + args.chunk]) for l in LANGS
            for k, i in enumerate(range(0, len(qs), args.chunk))]


def body(lang: str, qs: list[dict]) -> dict:
    user = "\n".join(json.dumps({"i": i, "en": q["en"]}, ensure_ascii=False) for i, q in enumerate(qs))
    b = {"model": args.model, "response_format": {"type": "json_schema", "json_schema": SCHEMA},
         "messages": [{"role": "system", "content": SYSTEM.format(lang=LANGS[lang])}, {"role": "user", "content": user}]}
    if args.model.startswith(("gpt-5", "o")):
        b["reasoning_effort"] = "minimal"
    else:
        b["temperature"] = 0
    return b


def ok(en: str, x: str) -> bool:
    return bool(x) and sorted(re.findall(r"\d+", en)) == sorted(re.findall(r"\d+", x)) and en.count("$") == x.count("$")


def load_cache() -> dict[tuple[str, str], str]:
    return {(r["lang"], r["id"]): r["text"] for r in jl(CACHE)}


def save_cache(c: dict) -> None:
    CACHE.write_text("".join(json.dumps({"lang": l, "id": i, "text": t}, ensure_ascii=False) + "\n"
                             for (l, i), t in c.items()))


def client():
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key.startswith("sk-"):
        sys.exit("OPENAI_API_KEY missing or not an OpenAI secret key (sk-...): source ~/.config/openai/env")
    from openai import OpenAI
    return OpenAI()


def write_requests(todo) -> None:
    REQ.write_text("".join(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                                       "body": body(l, qs)}, ensure_ascii=False) + "\n" for cid, l, qs in todo))


if args.cmd in ("status", "collect", "cancel") and not BATCHES.exists():
    sys.exit(f"no batches submitted yet ({BATCHES} missing): run `submit` first")

if args.cmd == "prepare":
    import tiktoken
    cs = chunks()
    write_requests(cs)
    enc = tiktoken.get_encoding("o200k_base")
    n_in = sum(len(enc.encode(json.dumps(body(l, qs)["messages"], ensure_ascii=False))) for _, l, qs in cs)
    # output: the questions in X (low-resource languages: ~1.8x the English tokens) + JSON overhead
    n_out = int(sum(len(enc.encode(q["en"])) for _, _, qs in cs for q in qs) * 1.8 + 10 * sum(len(qs) for *_, qs in cs))
    pin, pout = PRICE.get(args.model, (float("nan"),) * 2)
    print(f"{len(questions())} questions x {len(LANGS)} languages, {len(cs)} requests -> {REQ}")
    print(f"~{n_in / 1e6:.2f}M input + ~{n_out / 1e6:.2f}M output tokens; {args.model} batch: "
          f"~${n_in / 1e6 * pin + n_out / 1e6 * pout:.2f}  (smaller: --n; delete {Q} to resample)")

elif args.cmd == "test":
    cl = client()
    for l in LANGS:
        qs = questions()[:2]
        r = cl.chat.completions.create(**body(l, qs))
        for t in json.loads(r.choices[0].message.content)["translations"]:
            print(f"[{l}] {qs[t['i']]['en'][:150]}\n   -> {t['text'][:150]}  ok={ok(qs[t['i']]['en'], t['text'])}")

elif args.cmd == "submit":
    batches = json.loads(BATCHES.read_text()) if BATCHES.exists() else []
    if [b for b in batches if not b.get("collected") and not b.get("cancelled")]:
        sys.exit("submitted batches are not collected yet: status / collect first (else they are paid twice)")
    cache = load_cache()
    todo = [c for c in chunks() if not args.missing or any((c[1], q["id"]) not in cache for q in c[2])]
    if not todo:
        sys.exit("nothing to submit")
    cl = client()
    for k in range(0, len(todo), args.max_requests):
        write_requests(todo[k:k + args.max_requests])
        f = cl.files.create(file=REQ.open("rb"), purpose="batch")
        b = cl.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h",
                              metadata={"job": "math-mt"})
        batches.append({"id": b.id, "n_requests": len(todo[k:k + args.max_requests]), "time": time.ctime()})
        BATCHES.write_text(json.dumps(batches, indent=1))
        print(f"batch {b.id}: {batches[-1]['n_requests']} requests")

elif args.cmd == "status":
    cl = client()
    for b in json.loads(BATCHES.read_text()):
        r = cl.batches.retrieve(b["id"])
        print(b["id"], r.status, r.request_counts, "(collected)" if b.get("collected") else "")

elif args.cmd == "collect":
    cl, cs = client(), {c[0]: c for c in chunks()}
    cache, failed, n_new = load_cache(), [], 0
    tried = {(x.get("lang"), x.get("id")) for x in jl(FAILED)}
    batches = json.loads(BATCHES.read_text())
    for b in batches:
        r = cl.batches.retrieve(b["id"])
        if r.status not in ("completed", "cancelled", "expired") or b.get("collected"):
            print(b["id"], r.status, "(collected)" if b.get("collected") else "")
            continue
        for fid in [r.output_file_id, r.error_file_id]:
            if not fid:
                continue
            for line in cl.files.content(fid).text.splitlines():
                o = json.loads(line)
                _, lang, qs = cs[o["custom_id"]]
                try:
                    got = {t["i"]: t["text"].strip() for t in json.loads(
                        o["response"]["body"]["choices"][0]["message"]["content"])["translations"]}
                except Exception as e:
                    failed.append({"custom_id": o["custom_id"], "error": str(o.get("error") or e)[:300]})
                    continue
                for i, q in enumerate(qs):
                    x = got.get(i, "")
                    if ok(q["en"], x) or (x and (lang, q["id"]) in tried):
                        cache[(lang, q["id"])] = x
                        n_new += 1
                    else:
                        failed.append({"lang": lang, "id": q["id"], "en": q["en"], "text": x})
        b["collected"] = True
    save_cache(cache)
    with FAILED.open("a") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in failed)
    BATCHES.write_text(json.dumps(batches, indent=1))
    total = len(LANGS) * len(questions())
    print(f"+{n_new} -> {len(cache)}/{total} cached; {len(failed)} failed (-> {FAILED})")

elif args.cmd == "accept":
    cache, n = load_cache(), 0
    for x in jl(FAILED):
        if x.get("text") and (x["lang"], x["id"]) not in cache:
            cache[(x["lang"], x["id"])] = x["text"]
            n += 1
    save_cache(cache)
    print(f"+{n} accepted -> {len(cache)}/{len(LANGS) * len(questions())} cached")

elif args.cmd == "cancel":
    cl, batches = client(), json.loads(BATCHES.read_text())
    for b in batches:
        if b["id"] in args.batch:
            print(b["id"], cl.batches.cancel(b["id"]).status)
            b["cancelled"] = True
    BATCHES.write_text(json.dumps(batches, indent=1))

elif args.cmd == "write":
    cache, qs = load_cache(), questions()
    for l in LANGS:
        rows = [{"id": q["id"], "source": q["source"], "src": cache[(l, q["id"])], "tgt": q["en"]}
                for q in qs if (l, q["id"]) in cache]
        out = Path(f"data/train/MT/math/{l}.jsonl")
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"-> {out}: {len(rows)}/{len(qs)} rows" + ("" if len(rows) == len(qs) else "  (missing: collect / submit --missing)"))
