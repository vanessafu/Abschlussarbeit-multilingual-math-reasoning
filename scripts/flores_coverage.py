"""Language coverage probe for a model on FLORES+.

1. Tokenizer parity ratio:  total tokens of all X sentences / total tokens of the aligned English sentences.
2. X -> EN translation with the model, scored with chrF++ (sacrebleu CHRF(word_order=2)) against the English reference.

Requires data from scripts/download_flores.py.

Usage:
    python scripts/flores_coverage.py --split devtest --model Qwen/Qwen3-1.7B
    python scripts/flores_coverage.py --parity-only        # tokenizer only, no GPU
"""
import argparse
import json
import re
import sys
from pathlib import Path

from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from download_flores import HIGH_RESOURCE, LANGS  # noqa: E402

PROMPT = (
    "Translate the following {lang} text into English. "
    "Output only the English translation, nothing else.\n\n{text}"
)


def load_split(data_dir, split, lang):
    with (Path(data_dir) / split / f"{lang}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def parity(tok, texts, en_texts):
    n_x = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    n_en = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in en_texts)
    return n_x, n_en, n_x / n_en


def translate(llm, tok, lang_name, texts, max_tokens):
    from vllm import SamplingParams

    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(lang=lang_name, text=t)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3: no <think> block
        )
        for t in texts
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens))
    hyps = [o.outputs[0].text for o in outs]
    # strip any leftover (empty) think block
    return [re.sub(r"<think>.*?</think>", "", h, flags=re.S).strip() for h in hyps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--split", default="devtest", choices=["dev", "devtest"])
    ap.add_argument("--data", default="data/flores_plus")
    ap.add_argument("--out", default="results/flores_coverage")
    ap.add_argument("--langs", nargs="+", default=[l for l in LANGS if l != "eng_Latn"])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.model.replace("/", "__") / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    en = load_split(args.data, args.split, "eng_Latn")
    chrf = CHRF(word_order=2)  # chrF++

    llm = None
    if not args.parity_only:
        from vllm import LLM
        llm = LLM(model=args.model, dtype="bfloat16")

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
        if llm is not None:
            hyps = translate(llm, tok, LANGS[lang], src, args.max_tokens)
            row["chrf++"] = round(chrf.corpus_score(hyps, [en]).score, 2)
            with (out_dir / f"{lang}.jsonl").open("w", encoding="utf-8") as f:
                for s, h, r in zip(src, hyps, en):
                    f.write(json.dumps({"src": s, "hyp": h, "ref": r}, ensure_ascii=False) + "\n")
        rows.append(row)
        print(row, flush=True)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"\n{'lang':10s} {'res':5s} {'parity':>7s} {'chrF++':>7s}")
    for r in sorted(rows, key=lambda r: r.get("chrf++", -r["parity"]), reverse=True):
        print(f"{r['lang']:10s} {r['resource']:5s} {r['parity']:7.2f} {r.get('chrf++', float('nan')):7.2f}")
    print(f"\nsaved -> {out_dir}")


if __name__ == "__main__":
    main()
