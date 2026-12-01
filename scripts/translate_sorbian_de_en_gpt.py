"""English side for the Sorbian MT data: the German side of the de-hsb / de-dsb train csvs and dev jsonls is
translated into English by an OpenAI model through the Batch API (50% price, results within 24 h), so that
hsb / dsb -> en can be trained (configs/train_mt_v3en_8b_outer.yaml) instead of hsb / dsb -> de.

Run on the LOGIN node (compute nodes have no internet). Key: export OPENAI_API_KEY=... (never in the repo).

    python scripts/translate_sorbian_de_en_gpt.py prepare            # requests + token / cost estimate, no API call
    python scripts/translate_sorbian_de_en_gpt.py test               # 1 chunk of 5, normal API (< $0.01): key + format
    python scripts/translate_sorbian_de_en_gpt.py submit             # upload + create batch(es) (costs money)
    python scripts/translate_sorbian_de_en_gpt.py status             # progress of the submitted batches
    python scripts/translate_sorbian_de_en_gpt.py collect            # download finished results -> cache
    python scripts/translate_sorbian_de_en_gpt.py submit --missing   # re-submit only chunks that failed / are missing
    python scripts/translate_sorbian_de_en_gpt.py accept             # take the non-empty failed ones as they are (check first)
    python scripts/translate_sorbian_de_en_gpt.py cancel --batch <id> ...  # stop batches (finished requests are kept)
    python scripts/translate_sorbian_de_en_gpt.py write              # cache -> *.en.csv / *.en.jsonl (new "en" column)

Every distinct German sentence (train + dev, hsb + dsb) is translated once; --chunk sentences per request, the model
returns {"translations": [{"i", "en"}]} (strict JSON schema), checked: every i present, non-empty, the digits of the
German sentence kept (else the chunk is re-sent with --missing; a 2nd mismatch is accepted). Outputs keep every row and its order of the input
(mmr.train samples the same 20k rows (seed 0) as for -> de), "write" refuses if a sentence has no translation.
State: $OUT_DIR (default data/train/MT/sorbian/gpt_de_en/): requests.jsonl, batches.json, cache.jsonl, failed.jsonl.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

TRAIN = {l: Path(f"data/train/MT/sorbian/train_de-{l}_2026.csv") for l in ["hsb", "dsb"]}
DEV = {l: Path(f"data/dev/MT/de-{l}_mt_dev.jsonl") for l in ["hsb", "dsb"]}
SYSTEM = ("You are a professional German-English translator. Translate each German sentence into natural, faithful "
          "English. Keep names, numbers and units exactly; do not add, explain or omit anything. Each sentence is "
          "independent. Return every index exactly once.")
SCHEMA = {"name": "translations", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["translations"],
    "properties": {"translations": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["i", "en"],
        "properties": {"i": {"type": "integer"}, "en": {"type": "string"}}}}}}}
PRICE = {  # USD per 1M tokens, Batch API (= 50% of standard); check https://developers.openai.com/api/docs/pricing
    "gpt-4.1-mini": (0.20, 0.80), "gpt-4.1": (1.00, 4.00), "gpt-5-mini": (0.125, 1.00), "gpt-4o-mini": (0.075, 0.30)}

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["prepare", "test", "submit", "status", "collect", "accept", "cancel", "write"])
p.add_argument("--model", default="gpt-4.1-mini")
p.add_argument("--chunk", type=int, default=40, help="sentences per request")
p.add_argument("--max_requests", type=int, default=400, help="requests per batch (enqueued-token limit of low tiers)")
p.add_argument("--missing", action="store_true", help="submit: only chunks without a valid cached translation")
p.add_argument("--batch", nargs="+", help="cancel: batch ids")
p.add_argument("--out_dir", default=os.environ.get("OUT_DIR", "data/train/MT/sorbian/gpt_de_en"))
args = p.parse_args()
OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
REQ, BATCHES, CACHE, FAILED = OUT / "requests.jsonl", OUT / "batches.json", OUT / "cache.jsonl", OUT / "failed.jsonl"


def german() -> list[str]:
    """Distinct German sentences of all four files, in a fixed order."""
    seen = {}
    for l in ["hsb", "dsb"]:
        for s in pd.read_csv(TRAIN[l], keep_default_na=False)["de"]:
            seen.setdefault(str(s).strip(), None)
        for x in DEV[l].open():
            seen.setdefault(json.loads(x)["de"].strip(), None)
    return [s for s in seen if s]


def numbers(s: str) -> list[str]:
    """digit groups: "3,5" = "3.5", "1.000" = "1,000" (German / English separators)"""
    return sorted(re.findall(r"\d+", s))


def load_cache() -> dict[str, str]:
    c = {}
    if CACHE.exists():
        for x in CACHE.open():
            r = json.loads(x)
            c[r["de"]] = r["en"]
    return c


def chunks() -> list[tuple[str, list[str]]]:
    de = german()
    return [(f"c{k:05d}", de[i:i + args.chunk]) for k, i in enumerate(range(0, len(de), args.chunk))]


def body(sents: list[str]) -> dict:
    user = "\n".join(json.dumps({"i": i, "de": s}, ensure_ascii=False) for i, s in enumerate(sents))
    b = {"model": args.model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
         "response_format": {"type": "json_schema", "json_schema": SCHEMA}}
    if args.model.startswith(("gpt-5", "o")):
        b["reasoning_effort"] = "minimal"
    else:
        b["temperature"] = 0
    return b


def client():
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        sys.exit("OPENAI_API_KEY is not set (export it in the shell, do not write it into a file in the repo)")
    if not key.startswith("sk-"):
        sys.exit(f"OPENAI_API_KEY starts with {key[:4]!r}: an OpenAI secret key starts with 'sk-' (sk-proj-...); "
                 "create one at https://platform.openai.com/api-keys")
    from openai import OpenAI
    return OpenAI()


def write_requests(todo: list[tuple[str, list[str]]]) -> None:
    with REQ.open("w") as f:
        for cid, sents in todo:
            f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                                "body": body(sents)}, ensure_ascii=False) + "\n")


if args.cmd == "prepare":
    import tiktoken
    cs = chunks()
    write_requests(cs)
    enc = tiktoken.get_encoding("o200k_base")
    n_in = sum(len(enc.encode(json.dumps(body(s)["messages"], ensure_ascii=False))) for _, s in cs)
    n_out = int(sum(len(enc.encode(x)) for _, s in cs for x in s) * 1.1 + 12 * sum(len(s) for _, s in cs))
    pin, pout = PRICE.get(args.model, (float("nan"),) * 2)
    print(f"{sum(len(s) for _, s in cs)} distinct German sentences, {len(cs)} requests of <= {args.chunk} -> {REQ}")
    print(f"~{n_in / 1e6:.2f}M input + ~{n_out / 1e6:.2f}M output tokens; {args.model} batch: "
          f"~${n_in / 1e6 * pin + n_out / 1e6 * pout:.2f}")

elif args.cmd == "test":
    sents = chunks()[0][1][:5]
    r = client().chat.completions.create(**body(sents))
    got = json.loads(r.choices[0].message.content)["translations"]
    for t in got:
        print(f"{sents[t['i']]}\n  -> {t['en']}")
    print(f"ok: {len(got)}/{len(sents)} translations, usage {r.usage.prompt_tokens} in / {r.usage.completion_tokens} out")

elif args.cmd == "submit":
    cache, cs = load_cache(), chunks()
    todo = [(c, s) for c, s in cs if not args.missing or any(x not in cache for x in s)]
    if not todo:
        sys.exit("nothing to submit: every sentence is cached")
    batches = json.loads(BATCHES.read_text()) if BATCHES.exists() else []
    open_ = [b["id"] for b in batches if not b.get("collected") and not b.get("cancelled")]
    if open_:  # else their sentences are not cached yet and would be paid twice
        sys.exit(f"{len(open_)} submitted batches are not collected yet: wait (status), then collect; "
                 "submit again only after that")
    cl = client()
    for k in range(0, len(todo), args.max_requests):
        part = todo[k:k + args.max_requests]
        write_requests(part)
        f = cl.files.create(file=REQ.open("rb"), purpose="batch")
        b = cl.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h",
                              metadata={"job": "sorbian-de-en"})
        batches.append({"id": b.id, "n_requests": len(part), "model": args.model, "time": time.ctime()})
        BATCHES.write_text(json.dumps(batches, indent=1))
        print(f"batch {b.id}: {len(part)} requests")

elif args.cmd in ("status", "collect", "cancel") and not BATCHES.exists():
    sys.exit(f"no batches submitted yet ({BATCHES} missing): run `submit` first")

elif args.cmd == "status":
    cl = client()
    for b in json.loads(BATCHES.read_text()):
        r = cl.batches.retrieve(b["id"])
        print(b["id"], r.status, r.request_counts, "| errors:", r.errors.data[:2] if r.errors else None)

elif args.cmd == "collect":
    cl, cs = client(), dict(chunks())
    cache, n_new, failed = load_cache(), 0, []
    # a number mismatch is accepted on the 2nd try (e.g. "14.30 Uhr" -> "2:30 pm" is right)
    tried = {json.loads(x).get("de") for x in FAILED.open()} if FAILED.exists() else set()
    batches = json.loads(BATCHES.read_text())
    for b in batches:
        r = cl.batches.retrieve(b["id"])
        if r.status not in ("completed", "cancelled", "expired") or b.get("collected"):  # cancelled: partial output
            print(b["id"], r.status, "(collected)" if b.get("collected") else "")
            continue
        for fid in [r.output_file_id, r.error_file_id]:
            if not fid:
                continue
            for line in cl.files.content(fid).text.splitlines():
                o = json.loads(line)
                sents = cs.get(o["custom_id"])
                try:
                    msg = o["response"]["body"]["choices"][0]["message"]["content"]
                    got = {t["i"]: t["en"].strip() for t in json.loads(msg)["translations"]}
                except Exception as e:  # error line / refusal / broken JSON
                    failed.append({"custom_id": o["custom_id"], "error": str(o.get("error") or e)[:300]})
                    continue
                for i, de in enumerate(sents or []):
                    en = got.get(i, "")
                    if en and (numbers(en) == numbers(de) or de in tried):
                        cache[de] = en
                        n_new += 1
                    else:
                        failed.append({"custom_id": o["custom_id"], "i": i, "de": de, "en": en})
        b["collected"] = True
    with CACHE.open("w") as f:
        for de, en in cache.items():
            f.write(json.dumps({"de": de, "en": en}, ensure_ascii=False) + "\n")
    with FAILED.open("a") as f:
        for x in failed:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    BATCHES.write_text(json.dumps(batches, indent=1))
    total = len(german())
    print(f"+{n_new} -> {len(cache)}/{total} sentences cached; {len(failed)} failed (-> {FAILED}); "
          f"missing {total - len(cache)}: `submit --missing` re-sends their chunks")

elif args.cmd == "accept":  # after reading failed.jsonl: digit mismatches that are right (3,000 / 5 p.m. / five)
    cache, n = load_cache(), 0
    for x in FAILED.open():
        r = json.loads(x)
        if r.get("de") and r.get("en") and r["de"] not in cache:
            cache[r["de"]] = r["en"]
            n += 1
    with CACHE.open("w") as f:
        for de, en in cache.items():
            f.write(json.dumps({"de": de, "en": en}, ensure_ascii=False) + "\n")
    print(f"+{n} accepted from {FAILED} -> {len(cache)}/{len(german())} sentences cached")

elif args.cmd == "cancel":
    cl, batches = client(), json.loads(BATCHES.read_text())
    for b in batches:
        if b["id"] in args.batch:
            r = cl.batches.cancel(b["id"])
            b["cancelled"] = True  # collect still reads what it finished before the cancel
            print(b["id"], r.status)
    BATCHES.write_text(json.dumps(batches, indent=1))

elif args.cmd == "write":
    cache = load_cache()
    missing = [s for s in german() if s not in cache]
    if missing:
        sys.exit(f"{len(missing)} sentences have no translation yet (collect / submit --missing); e.g. {missing[:3]}")
    for l in ["hsb", "dsb"]:
        df = pd.read_csv(TRAIN[l], keep_default_na=False)
        df["en"] = [cache.get(str(s).strip(), "") for s in df["de"]]
        out = TRAIN[l].with_suffix(".en.csv")
        df.to_csv(out, index=False)
        rows = [json.loads(x) for x in DEV[l].open()]
        for r in rows:
            r["en"] = cache.get(r["de"].strip(), "")
        dev = DEV[l].with_suffix(".en.jsonl")
        dev.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"-> {out} ({len(df)} rows), {dev} ({len(rows)} rows)")
