"""Download PolyMath (Qwen/PolyMath) as data/polymath/<level>/<lang>/data.jsonl.

PluraMath (tum-nlp/PluraMath) extends PolyMath to more languages with the same
levels and fields, so it goes into the same directory.

Token: set HF_TOKEN in the environment, otherwise huggingface_hub.login() prompts for it.

Usage:
    python scripts/download_polymath.py              # en, de, sw; low, medium (default)
    python scripts/download_polymath.py --repo tum-nlp/PluraMath --langs hsb dsb uz
"""
import argparse
import json
import tempfile
from pathlib import Path

import huggingface_hub
from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/PolyMath")
    ap.add_argument("--levels", nargs="+", default=["low", "medium"])
    ap.add_argument("--langs", nargs="+", default=["en", "de", "sw"])
    ap.add_argument("--out", default="data/polymath")
    args = ap.parse_args()

    # HF_TOKEN env var or a token saved by an earlier login; otherwise prompt for it
    if huggingface_hub.get_token() is None:
        huggingface_hub.login()

    # temporary cache: the group inode quota on $WORK (default HF cache) is nearly used up
    with tempfile.TemporaryDirectory() as cache_dir:
        for level in args.levels:
            for lang in args.langs:
                ds = load_dataset(args.repo, lang, split=level, cache_dir=cache_dir)
                out_dir = Path(args.out) / level / lang
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / "data.jsonl"
                with path.open("w", encoding="utf-8") as f:
                    for row in ds:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{level:8s} {lang:4s} {len(ds):5d} -> {path}")


if __name__ == "__main__":
    main()
