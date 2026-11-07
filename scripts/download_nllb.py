"""Raw MT training data from NLLB (allenai/nllb, eng_Latn-{hau,swh,uzn}_Latn): the best pairs by LASER score,
pre-filtered on the metadata fields, as input for scripts/clean_mt.py. Run on the login node (internet).

    python scripts/download_nllb.py                   # -> data/train/MT/v1/raw/nllb/{lang}.jsonl + report.md
    python scripts/download_nllb.py --max-pairs 1000  # smoke test

The Hub repo only has a loading script (datasets >= 4 cannot run it); it reads
storage.googleapis.com/allennlp-data-bucket/nllb/eng_Latn-<lang>.gz, a TSV sorted by LASER score (decreasing):
    eng, x, laser_score, eng LID, x LID, eng source, eng URL, x source, x URL
The file is streamed from the top and reading stops once --max-pairs pairs are kept or the LASER score falls below
--min-laser, so for swh / uzn (23M / 31M pairs) only the first few % are downloaded. A fixed LASER threshold would
give very different amounts per language (>= 1.1: ~95k hau rows vs. millions for swh / uzn); taking the top pairs
per language gives a per-language threshold (in the report).

Field filters, in this order (each pair is counted under the first one that drops it):
    lid        NLLB's own LID score < --min-lid on either side
    short      fewer than --min-words words on either side (same as clean_mt.py, so they don't use up the budget)
    religious  URL from a religious site (jw.org, Bible / Quran sites, ...: 33% of the top swh pairs) or scripture
               words on the English side (Allah, verily, thee, the Lord, ...); formulaic, archaic register, verse
               numbers. --keep-religious keeps them
    duplicate  the x side or the English side was seen before (casefolded); 21-25% of the top swh / uzn x sides
    domain     more than --max-per-domain pairs from one website (e.g. 13k thoughtco.com in the top hau pairs)
Row: {"src": x, "tgt": English, "laser_score", "lid_src_nllb", "lid_tgt_nllb", "src_source", "tgt_source",
      "src_url", "tgt_url"} (URL None if not from Common Crawl; clean_mt.py checks it against the adult blocklist).
"""

import argparse
import gzip
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

URL = "https://storage.googleapis.com/allennlp-data-bucket/nllb/eng_Latn-{lang}.gz"
RELIGIOUS = re.compile(r"jw\.org|jw-cdn|watchtower|bible|biblia|bibilia|biblica|alkitab|scripture|stepbible|church|"
                       r"quran|koran|qur-an|surah|sura-|ayat|tafsir|hadith|sunnah|islam|alhidaaya|al-islam|"
                       r"ziyouz\.com/books/islom|muslim|tanzil|sermon|gospel|kanisa|catholic|vatican|lds\.org|"
                       r"churchofjesuschrist|biblegateway|quranenc|hadeeth|kingdomsalvation|universalunity|"
                       r"godfatherofall|holylove|namoz|masjid|mosque", re.I)
# scripture register on the English side (the URLs miss e.g. Quran threads on forums: "the Lord of the universe")
SCRIPTURE = re.compile(r"\b(Allah|Allāh|Jehovah|verily|unto|thee|thou|thy|thine|hath|shalt|ye|the Lord|Almighty God|"
                       r"Prophet|Messenger of)\b")

p = argparse.ArgumentParser()
p.add_argument("--langs", nargs="+", default=["hau_Latn", "swh_Latn", "uzn_Latn"])
p.add_argument("--out", default="data/train/MT/v1/raw/nllb")
p.add_argument("--max-pairs", type=int, default=80000, help="per language")
p.add_argument("--min-laser", type=float, default=1.07, help="never go below this, even if --max-pairs is not reached")
p.add_argument("--min-lid", type=float, default=0.9)
p.add_argument("--min-words", type=int, default=5)
p.add_argument("--max-per-domain", type=int, default=1600, help="2%% of 80k")
p.add_argument("--keep-religious", action="store_true")
args = p.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
report = ["# NLLB raw data (scripts/download_nllb.py)\n", f"Settings: `{json.dumps(vars(args))}`\n",
          "| lang | rows read | lid | short | religious | duplicate | domain | kept | LASER of the last kept pair | "
          "stopped because |", "|---|---|---|---|---|---|---|---|---|---|"]
for lang in args.langs:
    dropped, domains, seen_x, seen_en, kept = Counter(), Counter(), set(), set(), []
    n, last, why = 0, None, "end of file"
    with urllib.request.urlopen(URL.format(lang=lang)) as resp, gzip.open(resp, "rt", encoding="utf-8") as f:
        for line in f:
            en, x, laser, lid_en, lid_x, src_en, url_en, src_x, url_x = line.rstrip("\n").split("\t")
            laser = float(laser)
            if laser < args.min_laser:
                why = f"LASER < {args.min_laser}"
                break
            n += 1
            url_en, url_x = (None if u in ("", "_") else u.strip() for u in (url_en, url_x))
            domain = urlparse(url_x or url_en or "").netloc.lower().removeprefix("www.")
            kx, ken = " ".join(x.casefold().split()), " ".join(en.casefold().split())
            if min(float(lid_en), float(lid_x)) < args.min_lid:
                reason = "lid"
            elif min(len(x.split()), len(en.split())) < args.min_words:
                reason = "short"
            elif not args.keep_religious and (RELIGIOUS.search(f"{url_x or ''} {url_en or ''}") or SCRIPTURE.search(en)):
                reason = "religious"
            elif kx in seen_x or ken in seen_en:
                reason = "duplicate"
            elif domain and domains[domain] >= args.max_per_domain:
                reason = "domain"
            else:
                reason = None
            seen_x.add(kx)
            seen_en.add(ken)
            if reason:
                dropped[reason] += 1
                continue
            domains[domain] += 1
            kept.append({"src": x, "tgt": en, "laser_score": laser, "lid_src_nllb": float(lid_x),
                         "lid_tgt_nllb": float(lid_en), "src_source": src_x, "tgt_source": src_en,
                         "src_url": url_x, "tgt_url": url_en})
            last = laser
            if len(kept) >= args.max_pairs:
                why = f"{args.max_pairs} pairs kept"
                break
    with open(out / f"{lang}.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    row = (f"| {lang} | {n} | " + " | ".join(str(dropped[k]) for k in ["lid", "short", "religious", "duplicate", "domain"])
           + f" | {len(kept)} | {last} | {why} |")
    report.append(row)
    print(row, flush=True)
    report.append(f"\n{lang} top domains of the kept pairs: "
                  + ", ".join(f"{d or '(no URL)'} {c}" for d, c in domains.most_common(8)) + "\n")

(out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print("\n".join(report))
