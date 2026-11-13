"""Cleaning pipeline for the X -> English MT training data (hau, swh, uzn). Then scripts/build_mt_train.py.

    python scripts/download_cleaning_resources.py   # once, login node: models, decontamination + safety lists
    python scripts/download_nllb.py                  # raw/nllb/ (login node)
    python scripts/prepare_mt_raw.py                 # raw/{smolsent,smoldoc,mafand}/
    python scripts/clean_mt.py                       # GPU recommended (LaBSE, toxicity); the rest runs on CPU
    -> data/train/MT/v1/{lang}.clean.jsonl     kept pairs + "origin", "lid_src", "lid_tgt", "toxic", "labse", ...
    -> data/train/MT/v1/{lang}.removed.jsonl   dropped pairs with "reason" (the first stage that dropped them)
    -> data/train/MT/v1/clean_report.md        pairs left after every stage per language x origin + statistics

Input: data/train/MT/v1/raw/<origin>/{lang}.jsonl, {"src": <X>, "tgt": <English>} per line, optionally "laser_score",
"src_url", "tgt_url" (NLLB), "doc" (SMOL documents); other fields are passed through. Origins are read in the order
of ORIGINS, so when pairs are duplicates the copy from the human-translated source is kept.
Human-translated origins (--trusted: smoldoc, smolsent, mafand) skip the heuristic quality filters meant for mined
data (ratio, numbers, lid, labse; human translations may spell numbers out, and LID / LaBSE are unreliable on
paragraphs); everything else, safety and decontamination included, applies to all.
Stages, in this order (cheap ones first):
  0. normalize    Unicode NFC, whitespace collapsed. Uzbek: apostrophe variants (ʻ ʼ ‘ ’ ` ´) inside / after a letter
                  -> --uzn-apostrophe (default "'", which FLORES+ uzn_Latn uses: 2163x "'" vs. 7x "ʻ" in dev).
                  Hausa: hooked letters restored (HausaHooks): many web / MAFAND texts write ɓ ɗ ƙ ƴ as b d k y
                  (29% of the NLLB, 28% of the MAFAND sentences have a hooked letter, 73% in FLORES+ dev). Words
                  whose spelling in SMOL (careful orthography) is hooked in >= 90% of >= 3 occurrences get that
                  spelling (daya -> ɗaya, wadanda -> waɗanda); ambiguous ones stay (da "and" / ɗa "son"). On
                  held-out SMOL sentences with the hooks removed this restores 45% of the hooked words, with 0.25%
                  of the words wrongly hooked. build_mt_train.py then prefers hooked NLLB sentences.
     cyrillic     pairs with Cyrillic letters on either side are dropped (Uzbek Cyrillic is not transliterated).
     unsafe       pornographic / obscene: a URL (src_url / tgt_url) on the UT1 adult blocklist (4.6M domains,
                  subdomains included), or a word of the LDNOOBW English list (C4's filter) on the English side
                  (not the source: Swahili "wa kike" = female, Hausa "kike" = you (f.) are), minus
                  a few words that are mostly harmless in this data (domination, escort, big black, ...): ~0.5%
                  of the NLLB pairs each
  1. length       at least 5 words on both side
  2. ratio        character length ratio src / tgt within 0.5-2.0                                     (not trusted)
  3. copy         source ~ target (untranslated): identical after casefolding or difflib ratio >= --copy-max
  4. numbers      the sets of numbers (digits; 1,000 / 1.000 / 1 000 = 1000, 2,5 = 2.5) differ        (not trusted)
  5. duplicate    exact duplicates and duplicates after casefolding (pair-level, the first one is kept)
  6. contaminated either side matches a test / dev text: exactly (after normalizing case, punctuation, apostrophes)
                  or shares a word 8-gram with it. References: FLORES+ dev + devtest (all downloaded languages),
                  MAFAND test, MGSM test + few-shot exemplars (data/test/mgsm), AfriMGSM dev + test, PluraMath uz
  7. lid          GlotLID: P(source language) and P(English) >= --lid-min (0.9); probabilities of macro-language
                  variants are summed (swh + swc + swa, uzn + uzb): GlotLID calls 15/1012 FLORES+ swh sentences swc;
                  English + English-based creoles / Scots (jam, pcm, wes, sco), which GlotLID gives plain English
                  web sentences ("This is just the start of a real war" -> jam_Latn 1.0)            (not trusted)
     toxic        English side: P(toxic) >= --toxic-max (0.5) by s-nlp/roberta_toxicity_classifier (Jigsaw;
                  insults, threats, hate, obscenity): ~1% of the NLLB pairs. English only; the source side is
                  covered through its translation
  8. labse        LaBSE cosine >= --labse-min (0.75); and/or --laser-top F: keep the top F of the pairs by
                  laser_score (needs the field). CometKiwi is not part of it (see the thesis notes). (not trusted)
"""

import argparse
import difflib
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from mmr.utils import read_jsonl, write_jsonl

LID_LABELS = {"hau_Latn": {"hau_Latn"}, "swh_Latn": {"swh_Latn", "swc_Latn", "swa_Latn"},
              "uzn_Latn": {"uzn_Latn", "uzb_Latn"},
              "eng_Latn": {"eng_Latn", "sco_Latn", "jam_Latn", "pcm_Latn", "wes_Latn"}}
APOSTROPHES = "'ʻʼ‘’`´"
HOOKS = "ɓɗƙƴƁƊƘƳ"
MODELS = Path(os.environ.get("MMR_MODEL_ROOT", Path(os.environ.get("WORK", Path.home())) / "mmr" / "models"))
# LDNOOBW entries that are mostly harmless in this data (world domination, police escort, big black bird, ...)
BADWORD_EXCEPTIONS = {"domination", "escort", "big black", "xx", "girl on", "eunuch", "bastinado", "snatch",
                      "beaver", "suck", "sucks"}
CYRILLIC = re.compile(r"[Ѐ-ӿ]")


# --- normalization ---------------------------------------------------------------------------------------------

def normalize(text, lang, apostrophe):
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if lang == "uzn_Latn":  # oʻ / gʻ and the tutuq belgisi; quotes not attached to a letter stay
        text = re.sub(rf"(?<=\w)[{APOSTROPHES}]", apostrophe, text)
    return text


def match_key(text):
    """For matching across sources: NFKC, casefold, one apostrophe, no punctuation."""
    text = re.sub(f"[{APOSTROPHES}]", "'", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(re.sub(r"[^\w\s']", " ", text).split())


class HausaHooks:
    """Restores ɓ ɗ ƙ ƴ in words that a carefully spelled corpus (SMOL) almost always writes hooked."""
    PLAIN = str.maketrans("ɓɗƙƴƁƊƘƳ", "bdkyBDKY")
    WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")

    def __init__(self, texts, min_count=3, min_share=0.9):
        forms = {}
        for t in texts:
            for w in self.WORD.findall(unicodedata.normalize("NFC", t).lower()):
                forms.setdefault(w.translate(self.PLAIN), Counter())[w] += 1
        self.table = {}
        for plain, c in forms.items():
            best, n = c.most_common(1)[0]
            if best != plain and n >= min_count and n / sum(c.values()) >= min_share:
                self.table[plain] = best

    def _fix(self, m):
        w = m.group(0)
        h = self.table.get(w.lower())
        if not h:
            return w
        return h.upper() if w.isupper() and len(w) > 1 else (h[0].upper() + h[1:] if w[0].isupper() else h)

    def __call__(self, text):
        return self.WORD.sub(self._fix, text)


# --- cheap filters ---------------------------------------------------------------------------------------------

def numbers(text):
    t = re.sub(r"(?<=\d)[.,   ](?=\d{3}\b)", "", text)  # 1,000 / 1.000 / 1 000 -> 1000
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)  # 2,5 -> 2.5
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)}


def hook_rate(texts):
    texts = list(texts)
    return sum(any(c in t for c in HOOKS) for t in texts) / max(1, len(texts))


def is_copy(src, tgt, max_ratio):
    a, b = src.casefold(), tgt.casefold()
    return a == b or difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= max_ratio


# --- decontamination -------------------------------------------------------------------------------------------

def reference_texts():
    """{source name: [texts]}; multi-sentence texts (math problems) are also split into sentences."""
    refs = {}
    for split in ["dev", "devtest"]:
        refs[f"flores_{split}"] = [r["text"] for f in sorted(Path(f"data/flores_plus/{split}").glob("*.jsonl"))
                                   for r in read_jsonl(f)]
    refs["mafand_test"] = [t for f in sorted(Path("data/masakhane").glob("*/test.jsonl"))
                           for r in read_jsonl(f) for t in r["translation"].values()]
    refs["mgsm"] = [r[k] for f in sorted(Path("data/test/mgsm").glob("*.jsonl")) if f.stem.split(".")[0] != "mgsm"
                    and not f.stem.startswith("check") for r in read_jsonl(f) for k in ("question", "cot") if r.get(k)]
    refs["afrimgsm"] = [r["text"] for f in sorted(Path("data/decontam/afrimgsm").glob("*.jsonl")) for r in read_jsonl(f)]
    refs["pluramath_uz"] = [r["text"] for r in read_jsonl("data/decontam/pluramath/uz.jsonl")]
    for name, texts in refs.items():
        if not texts:
            raise SystemExit(f"No reference texts for {name}: run scripts/download_cleaning_resources.py / the "
                             "download scripts first")
        refs[name] = texts + [s for t in texts for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]
    return refs


class Contamination:
    N = 8

    def __init__(self, refs):
        self.exact, self.grams = {}, {}
        for name, texts in refs.items():
            for t in texts:
                k = match_key(t)
                self.exact.setdefault(k, name)
                for g in self.ngrams(k):
                    self.grams.setdefault(g, name)

    def ngrams(self, key):
        w = key.split()
        return [tuple(w[i:i + self.N]) for i in range(len(w) - self.N + 1)]

    def match(self, text):
        """(reference source, "exact" | "8gram") or None."""
        k = match_key(text)
        if k in self.exact:
            return self.exact[k], "exact"
        for g in self.ngrams(k):
            if g in self.grams:
                return self.grams[g], "8gram"
        return None


# --- unsafe content ------------------------------------------------------------------------------------------

class Unsafe:
    def __init__(self, domains_path="data/safety/ut1_adult_domains.txt", words_path="data/safety/ldnoobw_en.txt"):
        self.domains = {l.strip() for l in open(domains_path, encoding="utf-8") if l.strip()}
        words = [w.strip() for w in open(words_path, encoding="utf-8") if w.strip()]
        words = sorted(set(words) - BADWORD_EXCEPTIONS, key=len, reverse=True)
        self.words = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.I)

    def adult_url(self, url):
        host = urlparse(url).netloc.lower().split(":")[0].removeprefix("www.")
        parts = host.split(".")
        return any(".".join(parts[i:]) in self.domains for i in range(len(parts) - 1))

    def match(self, row):
        """Reason string or None."""
        for key in ("src_url", "tgt_url"):
            if row.get(key) and self.adult_url(row[key]):
                return "unsafe: adult URL"
        m = self.words.search(row["tgt"])
        return f"unsafe: {m.group(0).lower()}" if m else None


# --- model-based filters ---------------------------------------------------------------------------------------

def lid_scores(model, texts, lang):
    ok = LID_LABELS[lang]
    return [round(sum(p for p, label in model.f.predict(t, 5, 0.0, "strict") if label[len("__label__"):] in ok), 4)
            for t in texts]  # model.f: the C++ predict, fasttext's Python wrapper breaks with numpy 2


def toxicity(texts, model_path, batch_size=128):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device).eval()
    toxic = model.config.label2id.get("toxic", 1)
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.no_grad():
            out += torch.softmax(model(**batch).logits.float(), -1)[:, toxic].tolist()
    return [round(x, 4) for x in out]


def labse_cosine(src, tgt, model_name, batch_size=128):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = AutoTokenizer.from_pretrained(model_name), AutoModel.from_pretrained(model_name).to(device).eval()

    def embed(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=256,
                        return_tensors="pt").to(device)
            with torch.no_grad():
                out.append(torch.nn.functional.normalize(model(**batch).pooler_output, dim=-1).cpu())
        return torch.cat(out)

    return [round(x, 4) for x in (embed(src) * embed(tgt)).sum(-1).tolist()]


# --- pipeline --------------------------------------------------------------------------------------------------

ORIGINS = ["smoldoc", "smolsent", "mafand", "nllb"]  # reading order: duplicates keep the earlier origin
TRUSTED = ["smoldoc", "smolsent", "mafand"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="data/train/MT/v1", help="reads raw/<origin>/{lang}.jsonl, writes {lang}.clean.jsonl")
    p.add_argument("--langs", nargs="+", default=["hau_Latn", "swh_Latn", "uzn_Latn"])
    p.add_argument("--trusted", nargs="*", default=TRUSTED, help="human-translated origins")
    p.add_argument("--uzn-apostrophe", default="'")
    p.add_argument("--no-hooks", action="store_true", help="do not restore Hausa hooked letters")
    p.add_argument("--min-words", type=int, default=5)
    p.add_argument("--min-ratio", type=float, default=0.5)
    p.add_argument("--max-ratio", type=float, default=2.0)
    p.add_argument("--copy-max", type=float, default=0.8)
    p.add_argument("--lid-model", default=str(MODELS / "glotlid" / "model.bin"))
    p.add_argument("--lid-min", type=float, default=0.9)
    p.add_argument("--toxic-model", default=str(MODELS / "roberta_toxicity_classifier"))
    p.add_argument("--toxic-max", type=float, default=0.5, help=">= 1: skip the classifier")
    p.add_argument("--labse", default=str(MODELS / "LaBSE"))
    p.add_argument("--labse-min", type=float, default=0.75, help="<= -1: skip LaBSE")
    p.add_argument("--laser-top", type=float, help="keep this fraction of the NLLB pairs with the highest laser_score")
    p.add_argument("--limit", type=int, help="first N raw pairs per language and origin (smoke test)")
    args = p.parse_args()
    d = Path(args.dir)
    trusted = set(args.trusted)

    import fasttext
    lid = fasttext.load_model(args.lid_model)
    contamination = Contamination(reference_texts())
    unsafe = Unsafe()
    hooks = None if args.no_hooks else HausaHooks(
        r["src"] for o in ("smolsent", "smoldoc") for r in read_jsonl(d / "raw" / o / "hau_Latn.jsonl"))
    flores_hooks = {split: hook_rate(r["text"] for r in read_jsonl(f"data/flores_plus/{split}/hau_Latn.jsonl"))
                    for split in ["dev", "devtest"]}  # 73% vs. 41%: FLORES+ itself is not consistent

    stages = ["raw", "cyrillic", "unsafe", "length", "ratio", "copy", "numbers", "duplicate", "contaminated", "lid",
              "toxic", "labse"]
    table, notes, contam_sources = {}, [], {}
    for lang in args.langs:
        files = sorted((d / "raw").glob(f"*/{lang}.jsonl"),
                       key=lambda f: ORIGINS.index(f.parent.name) if f.parent.name in ORIGINS else len(ORIGINS))
        raw = [{**r, "origin": f.parent.name} for f in files for r in read_jsonl(f)[: args.limit]]
        origins = list(dict.fromkeys(r["origin"] for r in raw))
        apostrophes = Counter(c for r in raw for c in r["src"] if c in APOSTROPHES)
        removed, left = [], {o: {"raw": sum(r["origin"] == o for r in raw)} for o in origins}

        def drop(rows, stage, keep):
            """keep: True, or False / a more specific reason string to drop the row."""
            kept = []
            for r, k in zip(rows, keep):
                if k is True:
                    kept.append(r)
                else:
                    removed.append({**r, "reason": k or stage})
            for o in origins:
                left[o][stage] = sum(r["origin"] == o for r in kept)
            return kept

        def mined(rows, cond):
            """Apply a quality filter to the mined (not trusted) pairs only."""
            return [True if r["origin"] in trusted else cond(r) for r in rows]

        rows = [{**r, "src": normalize(r["src"], lang, args.uzn_apostrophe), "tgt": normalize(r["tgt"], "eng_Latn", "")}
                for r in raw]
        hooks_before = {o: hook_rate(r["src"] for r in rows if r["origin"] == o) for o in origins}
        if lang == "hau_Latn" and hooks:
            rows = [{**r, "src": hooks(r["src"])} for r in rows]
        rows = drop(rows, "cyrillic", [not CYRILLIC.search(r["src"] + r["tgt"]) for r in rows])
        rows = drop(rows, "unsafe", [unsafe.match(r) or True for r in rows])
        rows = drop(rows, "length", [all(args.min_words <= len(r[s].split()) for s in ("src", "tgt"))
                                     for r in rows])
        rows = drop(rows, "ratio", mined(rows, lambda r: args.min_ratio <= len(r["src"]) / len(r["tgt"]) <= args.max_ratio))
        rows = drop(rows, "copy", [not is_copy(r["src"], r["tgt"], args.copy_max) for r in rows])
        rows = drop(rows, "numbers", mined(rows, lambda r: numbers(r["src"]) == numbers(r["tgt"])))
        seen, keep = set(), []
        for r in rows:
            key = (r["src"].casefold(), r["tgt"].casefold())  # covers exact duplicates too
            keep.append(key not in seen)
            seen.add(key)
        rows = drop(rows, "duplicate", keep)
        hits = [contamination.match(r["src"]) or contamination.match(r["tgt"]) for r in rows]
        contam_sources[lang] = Counter(f"{src} ({how})" for src, how in filter(None, hits))
        rows = drop(rows, "contaminated", [True if h is None else f"contaminated: {h[0]} ({h[1]})" for h in hits])

        todo = [r for r in rows if r["origin"] not in trusted]
        for r, s_, t in zip(todo, lid_scores(lid, [r["src"] for r in todo], lang),
                            lid_scores(lid, [r["tgt"] for r in todo], "eng_Latn")):
            r["lid_src"], r["lid_tgt"] = s_, t
        rows = drop(rows, "lid", mined(rows, lambda r: min(r["lid_src"], r["lid_tgt"]) >= args.lid_min))

        if args.toxic_max < 1 and rows:
            for r, t in zip(rows, toxicity([r["tgt"] for r in rows], args.toxic_model)):
                r["toxic"] = t
        rows = drop(rows, "toxic", [r.get("toxic", 0) < args.toxic_max for r in rows])

        todo = [r for r in rows if r["origin"] not in trusted]
        if args.labse_min > -1 and todo:
            for r, c in zip(todo, labse_cosine([r["src"] for r in todo], [r["tgt"] for r in todo], args.labse)):
                r["labse"] = c
        cut = None
        if args.laser_top and todo:
            scores = sorted((r["laser_score"] for r in todo), reverse=True)
            cut = scores[max(0, int(len(scores) * args.laser_top) - 1)]
        rows = drop(rows, "labse", mined(rows, lambda r: r.get("labse", 1) >= args.labse_min
                                         and (cut is None or r["laser_score"] >= cut)))

        write_jsonl(rows, d / f"{lang}.clean.jsonl")
        write_jsonl(removed, d / f"{lang}.removed.jsonl")
        table[lang] = left
        note = f"- {lang}: source apostrophes before normalizing: " + (
            ", ".join(f"U+{ord(c):04X} {c} {n}" for c, n in apostrophes.most_common()) or "none")
        if lang == "hau_Latn":
            note += (f". Sentences with hooked letters (ɓ ɗ ƙ ƴ), raw -> kept after restoring "
                     f"({len(hooks.table) if hooks else 0} words in the SMOL lexicon): "
                     + ", ".join(f"{o} {hooks_before[o]:.1%} -> {hook_rate(r['src'] for r in rows if r['origin'] == o):.1%}"
                                 for o in origins)
                     + f"; FLORES+ dev {flores_hooks['dev']:.1%}, devtest {flores_hooks['devtest']:.1%}")
        notes.append(note)
        print(lang, left, flush=True)

    report = ["# MT training data cleaning\n", f"Settings: `{json.dumps(vars(args))}`\n",
              "Pairs left after each stage (stages in order, see scripts/clean_mt.py; trusted origins skip ratio, "
              "numbers, lid, labse):\n",
              "| lang | origin | " + " | ".join(stages) + " | kept |", "|---" * (len(stages) + 3) + "|"]
    for lang, per_origin in table.items():
        for o, left in per_origin.items():
            report.append(f"| {lang} | {o} | " + " | ".join(str(left.get(s, "")) for s in stages)
                          + f" | {left['labse'] / max(1, left['raw']):.1%} |")
    report += ["\n## Normalization\n"] + notes + ["\n## Contamination hits (reference source)\n"]
    report += [f"- {lang}: " + (", ".join(f"{k} {v}" for k, v in c.most_common()) or "none")
               for lang, c in contam_sources.items()]
    (d / "clean_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
