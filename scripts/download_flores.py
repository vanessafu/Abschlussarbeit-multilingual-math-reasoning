"""Download FLORES+ (openlanguagedata/flores_plus) for the selected languages.

Token: set HF_TOKEN in the environment, otherwise huggingface_hub.login() prompts for it.

Usage:
    python scripts/download_flores.py              # devtest only (default)
"""
import argparse
import json
from pathlib import Path

import huggingface_hub
from datasets import load_dataset

LOW_RESOURCE = {
    "heb_Hebr": "Hebrew",
    "hin_Deva": "Hindi",
    "hau_Latn": "Hausa",
    "npi_Deva": "Nepali",
    "sin_Sinh": "Sinhala",
    "tel_Telu": "Telugu",
    "khm_Khmr": "Khmer",
    "lao_Laoo": "Lao",
    "asm_Beng": "Assamese",
    "guj_Gujr": "Gujarati",
    "uzn_Latn": "Northern Uzbek",
    "kat_Geor": "Georgian",
    "swh_Latn": "Swahili",
}
HIGH_RESOURCE = {
    "eng_Latn": "English",
    "deu_Latn": "German",
    "cmn_Hans": "Chinese",
}
LANGS = {**HIGH_RESOURCE, **LOW_RESOURCE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["devtest"])
    ap.add_argument("--langs", nargs="+", default=list(LANGS))
    ap.add_argument("--out", default="data/flores_plus")
    args = ap.parse_args()

    # HF_TOKEN env var or a token saved by an earlier login; otherwise prompt for it
    if huggingface_hub.get_token() is None:
        huggingface_hub.login()

    for split in args.splits:
        out_dir = Path(args.out) / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for lang in args.langs:
            ds = load_dataset("openlanguagedata/flores_plus", lang, split=split)
            ds = ds.sort("id")  # keep rows aligned across languages
            path = out_dir / f"{lang}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for row in ds:
                    f.write(json.dumps({"id": row["id"], "text": row["text"]}, ensure_ascii=False) + "\n")
            print(f"{split:8s} {lang:10s} {len(ds):5d} -> {path}")


if __name__ == "__main__":
    main()
