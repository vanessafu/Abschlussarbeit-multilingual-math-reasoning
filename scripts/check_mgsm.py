"""Sanity checks for data/test/mgsm (made by scripts/prepare_mgsm.py), each language against English.
    python scripts/check_mgsm.py        # -> data/test/mgsm/check_report.md + check_flags.jsonl

1. Alignment: same answer per id; LaBSE retrieval (is the same-id English question the nearest
   of all English questions?).
2. Meaning: LaBSE cosine per pair; numbers in the question (digits + number words) vs English;
   length ratio outliers.
3. Translationese hints: English words left untranslated, English number format in German,
   US units/currency kept. These only flag items; reading them is still needed.
"""

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

NUMBER_WORDS = {  # value = position in the list
    "en": "zero one two three four five six seven eight nine ten eleven twelve",
    "de": "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf",
    "sw": "sifuri moja mbili tatu nne tano sita saba nane tisa kumi",
    "ha": "sifili ɗaya biyu uku huɗu biyar shida bakwai takwas tara goma",
    "uzn": "nol bir ikki uch toʻrt besh olti yetti sakkiz toʻqqiz oʻn",
}
NUMBER_WORDS = {lang: {w: i for i, w in enumerate(ws.split())} for lang, ws in NUMBER_WORDS.items()}
NUMBER_WORDS["en"] |= {"once": 1, "twice": 2, "double": 2, "pair": 2, "triple": 3, "dozen": 12, "half": 0.5}
NUMBER_WORDS["de"] |= {"ein": 1, "eine": 1, "einen": 1, "doppelt": 2, "dutzend": 12, "halb": 0.5, "hälfte": 0.5}
NUMBER_WORDS["sw"] |= {"nusu": 0.5, "dazeni": 12}
NUMBER_WORDS["ha"] |= {"daya": 1, "hudu": 4, "rabi": 0.5}
US_UNITS = {
    "en": r"\$|\b(dollars?|miles?|feet|foot|inch(es)?|pounds?|gallons?|ounces?|mph)\b",
    "de": r"\$|\b(dollar|meilen?|fuß|zoll|pfund|gallonen?|unzen?)\b",
    "sw": r"\$|\b(dola|maili|futi|inchi|pauni|galoni)\b",
    "ha": r"\$|\b(dala|mil|mila|inci|fam|galan|pounds?|mph)\b",
    "uzn": r"\$|\b(dollar|mil|milya|fut|dyuym|funt|gallon|unsiya)\b",
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def numbers(text, lang):
    """(digits, number words) found in text, as Counters of floats."""
    t = re.sub(r"(?<=\d)[.,\u00a0 ](?=\d{3}\b)", "", text)  # 1,000 / 1.000 / 1 000 -> 1000
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)  # 2,5 -> 2.5
    digits = Counter(float(x) for x in re.findall(r"\d+(?:\.\d+)?", t))
    words = Counter(float(NUMBER_WORDS[lang][w]) for w in re.findall(r"\w+", t.lower()) if w in NUMBER_WORDS[lang])
    return digits, words


def number_diff(en, x, lang):
    """Digits missing from / added in x vs en; a digit counts as present if the other side
    spells the same value as a word (three vs. 3)."""
    (de, we), (dx, wx) = numbers(en, "en"), numbers(x, lang)
    missing, extra = (de - dx) - wx, (dx - de) - we
    return sorted(missing.elements()), sorted(extra.elements())


def labse(texts, tok, model):
    embs = []
    for i in range(0, len(texts), 32):
        batch = tok(texts[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            embs.append(torch.nn.functional.normalize(model(**batch).pooler_output, dim=-1))
    return torch.cat(embs)


def leftover_english(x, en):
    names = set(re.findall(r"\b[A-Z][a-z]+", en))
    en_words = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", en)} - {n.lower() for n in names}
    return sorted({w.lower() for w in re.findall(r"[A-Za-z]{3,}", x)} & en_words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/test/mgsm")
    ap.add_argument("--langs", nargs="+", default=["de", "sw", "ha", "uzn"])
    ap.add_argument("--model", default="sentence-transformers/LaBSE")
    args = ap.parse_args()
    d = Path(args.dir)

    tok, model = AutoTokenizer.from_pretrained(args.model), AutoModel.from_pretrained(args.model).eval()
    report, flags = ["# MGSM data check (each language vs. en)\n"], []

    for suffix in ["", ".fewshot"]:
        en = load(d / f"en{suffix}.jsonl")
        en_q = [r["question"] for r in en]
        en_emb = labse(en_q, tok, model)
        report.append(f"\n## {'test' if not suffix else 'few-shot (train)'} split ({len(en)} problems)\n")
        report.append("| lang | ids/answers aligned | LaBSE retrieval acc | LaBSE cos mean (min) "
                      "| numbers differ | length outliers | leftover EN words | US units (en → x) |")
        report.append("|---|---|---|---|---|---|---|---|")
        for lang in args.langs:
            xs = load(d / f"{lang}{suffix}.jsonl")
            aligned = all(a["id"] == b["id"] and a["answer"] == b["answer"] for a, b in zip(en, xs)) and len(en) == len(xs)
            x_q = [r["question"] for r in xs]
            sims = labse(x_q, tok, model) @ en_emb.T
            pair = sims.diag().tolist()
            nearest = sims.argmax(dim=1).tolist()
            ratios = [len(x) / len(e) for x, e in zip(x_q, en_q)]
            med = statistics.median(ratios)
            q1, q3 = statistics.quantiles(ratios, n=4)[0], statistics.quantiles(ratios, n=4)[2]
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            cos_thr = statistics.mean(pair) - 2 * statistics.stdev(pair)
            unit_re = re.compile(US_UNITS[lang], re.I)
            n_units_en = sum(bool(re.search(US_UNITS["en"], q, re.I)) for q in en_q)
            n_units_x = sum(bool(unit_re.search(q)) for q in x_q)

            counts = Counter()
            for i, (e, x) in enumerate(zip(en_q, x_q)):
                missing, extra = number_diff(e, x, lang)
                reasons = {}
                if nearest[i] != i:
                    reasons["retrieval"] = f"nearest en = {en[nearest[i]]['id']}"
                if pair[i] < cos_thr:
                    reasons["low_cos"] = round(pair[i], 3)
                if missing or extra:
                    reasons["numbers"] = {"missing": missing, "extra": extra}
                if not lo <= ratios[i] <= hi:
                    reasons["length_ratio"] = round(ratios[i], 2)
                eng = leftover_english(x, e)
                if eng:
                    reasons["english_words"] = eng
                if lang == "de" and re.search(r"\d,\d{3}\b|\d\.\d{1,2}\b", x):
                    reasons["en_number_format"] = True
                counts.update(reasons.keys())
                if reasons:
                    flags.append({"split": "test" if not suffix else "train", "lang": lang, "id": en[i]["id"],
                                  "reasons": reasons, "en": e, lang: x})

            report.append(
                f"| {lang} | {'yes' if aligned else '**NO**'} | {sum(n == i for i, n in enumerate(nearest)) / len(xs):.1%} "
                f"| {statistics.mean(pair):.3f} ({min(pair):.3f}) | {counts['numbers']} "
                f"| {counts['length_ratio']} (median ratio {med:.2f}) | {counts['english_words']} "
                f"| {n_units_en} → {n_units_x} |")

    report.append("\nFlagged items (en vs. translation, with reasons): `check_flags.jsonl`.")
    (d / "check_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    with open(d / "check_flags.jsonl", "w", encoding="utf-8") as f:
        for fl in flags:
            f.write(json.dumps(fl, ensure_ascii=False) + "\n")
    print("\n".join(report))
    print(f"\n{len(flags)} flagged items -> {d / 'check_flags.jsonl'}")


if __name__ == "__main__":
    main()
