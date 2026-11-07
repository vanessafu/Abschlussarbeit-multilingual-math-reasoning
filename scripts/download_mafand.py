"""Download MAFAND-MT (masakhane/mafand) for en-hau and en-swa.

The Hub repo only holds a loading script (mafand.py), which datasets >= 4 no longer runs; this fetches the same
JSON-lines files the script reads from github.com/masakhane-io/lafand-mt (data/json_files/<pair>/{train,dev,test}.json).

    python scripts/download_mafand.py
    -> data/masakhane/{en-hau,en-swa}/{train,dev,test}.jsonl   one {"translation": {"en": ..., "<lang>": ...}} per line
"""

import argparse
import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/{pair}/{split}.json"

p = argparse.ArgumentParser()
p.add_argument("--pairs", nargs="+", default=["en-hau", "en-swa"])
p.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
p.add_argument("--out", default="data/masakhane")
args = p.parse_args()

for pair in args.pairs:
    for split in args.splits:
        with urllib.request.urlopen(URL.format(pair=pair, split=split)) as r:
            rows = [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line.strip()]
        path = Path(args.out) / pair / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{pair} {split}: {len(rows)} -> {path}")
