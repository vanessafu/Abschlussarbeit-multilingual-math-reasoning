"""Language coverage probe for a model on FLORES+.

1. Tokenizer parity ratio:  total tokens of all X sentences / total tokens of the aligned English sentences.
2. X -> EN translation with the model, scored with chrF++ (sacrebleu CHRF(word_order=2)) against the English reference.

Requires data from scripts/download_flores.py.

Usage:
    python scripts/flores_coverage.py                      # Qwen3-1.7B-Base, 5-shot
    python scripts/flores_coverage.py --limit 20           # smoke test
    python scripts/flores_coverage.py --parity-only        # tokenizer only, no GPU
    python scripts/flores_coverage.py --rescore            # re-score saved outputs, no GPU
"""
import argparse
import json
import sys
from pathlib import Path

from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from download_flores import HIGH_RESOURCE, LANGS  # noqa: E402
from mmr.prompts import build_mt_chat_prompt, build_mt_fewshot_prompt  # noqa: E402

# Base model: plain few-shot completion, no chat template ("Hausa: <src>\nEnglish: <tgt>\n\n" x shots); --chat (instruct
# models): the same shots in one user turn after mmr.prompts.MT_CHAT_INSTRUCTION, the model answers as the assistant. The first
# --shots sentences of the split serve as demonstrations and are excluded from chrF++ scoring (same subset for
# every language).


def load_split(data_dir, split, lang):
    with (Path(data_dir) / split / f"{lang}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def parity(tok, texts, en_texts):
    n_x = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    n_en = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in en_texts)
    return n_x, n_en, n_x / n_en


def translate(llm, lang_name, texts, shots, max_tokens, lora_request=None, chat_tok=None, tgt_name="English"):
    from vllm import SamplingParams

    if chat_tok is None:
        prompts = [build_mt_fewshot_prompt(t, shots, lang_name, tgt_name) for t in texts]
    else:
        prompts = [build_mt_chat_prompt(t, shots, lang_name, chat_tok, tgt_name) for t in texts]
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=["\n"])
    return [o.outputs[0].text.strip() for o in llm.generate(prompts, params, lora_request=lora_request)]


def failure_rates(chrf, srcs, hyps, refs):
    """Share of empty outputs, and of copies: outputs closer to the source than to the reference
    (sentence chrF++). Copying is undefined when source == reference (English)."""
    n = len(hyps)
    empty = sum(not h for h in hyps) / n
    if srcs == refs:
        return round(empty, 4), None
    copy = sum(
        bool(h) and chrf.sentence_score(h, [s]).score > chrf.sentence_score(h, [r]).score
        for s, h, r in zip(srcs, hyps, refs)
    ) / n
    return round(empty, 4), round(copy, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--name", help="results subdirectory (default: --model with / -> __)")
    ap.add_argument("--split", default="devtest", choices=["dev", "devtest"])
    ap.add_argument("--data", default="data/flores_plus")
    ap.add_argument("--out", default="results/flores_coverage")
    ap.add_argument("--langs", nargs="+", default=[l for l in LANGS])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="score only N sentences (smoke test)")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="score saved {lang}.jsonl outputs, no GPU")
    ap.add_argument("--chat", action="store_true", help="instruct model: chat template (see translate)")
    args = ap.parse_args()

    out_dir = Path(args.out) / (args.name or args.model.replace("/", "__")) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    en = load_split(args.data, args.split, "eng_Latn")
    chrf = CHRF(word_order=2)  # chrF++

    llm = None
    if not (args.parity_only or args.rescore):
        from vllm import LLM
        llm = LLM(model=args.model, dtype="bfloat16", seed=42)

    rows = []
    for lang in args.langs:
        src = load_split(args.data, args.split, lang)
        assert len(src) == len(en), f"{lang}: {len(src)} vs {len(en)} sentences"
        n_x, n_en, ratio = parity(tok, src, en)
        row = {
            "lang": lang,
            "name": LANGS[lang],
            "resource": "high" if lang in HIGH_RESOURCE else "low",
            "n_sents": len(src),
            "tokens_x": n_x,
            "tokens_en": n_en,
            "parity": round(ratio, 4),
        }
        if args.rescore:
            with (out_dir / f"{lang}.jsonl").open(encoding="utf-8") as f:
                saved = [json.loads(line) for line in f]
            test_src = [d["src"] for d in saved]
            hyps = [d["hyp"] for d in saved]
            refs = [d["prior_label"] for d in saved]
        elif llm is not None:
            k = args.shots
            end = None if args.limit is None else k + args.limit
            test_src, refs = src[k:end], en[k:end]
            hyps = translate(llm, LANGS[lang], test_src, list(zip(src[:k], en[:k])), args.max_tokens,
                             chat_tok=tok if args.chat else None)
            with (out_dir / f"{lang}.jsonl").open("w", encoding="utf-8") as f:
                for s, h, r in zip(test_src, hyps, refs):
                    f.write(json.dumps({"src": s, "hyp": h, "prior_label": r}, ensure_ascii=False) + "\n")
        if args.rescore or llm is not None:
            row["chrf++"] = round(chrf.corpus_score(hyps, [refs]).score, 2)
            row["n_scored"] = len(refs)
            row["empty_rate"], row["copy_rate"] = failure_rates(chrf, test_src, hyps, refs)
        rows.append(row)
        print(row, flush=True)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    def pct(v):
        return f"{100 * v:6.1f}%" if v is not None else f"{'-':>7s}"

    print(f"\n{'lang':10s} {'res':5s} {'parity':>7s} {'chrF++':>7s} {'empty':>7s} {'copy':>7s}")
    for r in sorted(rows, key=lambda r: r.get("chrf++", -r["parity"]), reverse=True):
        print(f"{r['lang']:10s} {r['resource']:5s} {r['parity']:7.2f} {r.get('chrf++', float('nan')):7.2f}"
              f" {pct(r.get('empty_rate'))} {pct(r.get('copy_rate'))}")
    print(f"\nsaved -> {out_dir}")


if __name__ == "__main__":
    main()
