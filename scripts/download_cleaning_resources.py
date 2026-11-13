"""Resources for scripts/clean_mt.py that are not in data/ yet (run on the login node, it needs the internet):

    python scripts/download_cleaning_resources.py
    -> $MMR_MODEL_ROOT/glotlid/model.bin              GlotLID v3 (cis-lmu/glotlid), fastText language ID
    -> $MMR_MODEL_ROOT/LaBSE/                         sentence-transformers/LaBSE (transformers weights only)
    -> $MMR_MODEL_ROOT/roberta_toxicity_classifier/   s-nlp/roberta_toxicity_classifier (English, Jigsaw)
    -> data/decontam/afrimgsm/{eng,hau,swa}.jsonl    AfriMGSM dev + test questions (masakhane/afrimgsm)
    -> data/decontam/pluramath/uz.jsonl              PluraMath Uzbek, all 4 levels (tum-nlp/PluraMath)
    -> data/safety/ut1_adult_domains.txt             UT1 blocklist, category adult (Univ. Toulouse; used for C4 /
                                                     RefinedWeb-style URL filtering)
    -> data/safety/ldnoobw_en.txt                    LDNOOBW English bad-word list (C4's text filter)

Rows: {"id", "text"}. Only the texts are needed, as references for decontamination.
"""

import csv
import io
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download

out = Path("data/decontam")
models = Path(os.environ.get("MMR_MODEL_ROOT", Path(os.environ.get("WORK", Path.home())) / "mmr" / "models"))
lid = models / "glotlid" / "model.bin"
if not lid.exists():
    lid.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download("cis-lmu/glotlid", "model.bin"), lid)
print(f"GlotLID -> {lid}")
snapshot_download("sentence-transformers/LaBSE", local_dir=models / "LaBSE",
                  allow_patterns=["config.json", "model.safetensors", "tokenizer*", "vocab.txt", "special_tokens_map.json"])
print(f"LaBSE -> {models / 'LaBSE'}")
snapshot_download("s-nlp/roberta_toxicity_classifier", local_dir=models / "roberta_toxicity_classifier",
                  allow_patterns=["*.json", "merges.txt", "vocab.json", "pytorch_model.bin"])
print(f"toxicity classifier -> {models / 'roberta_toxicity_classifier'}")


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} -> {path}")


for lang in ["eng", "hau", "swa"]:
    rows = []
    for split in ["dev", "test"]:
        path = hf_hub_download("masakhane/afrimgsm", f"data/{lang}/{split}.tsv", repo_type="dataset")
        reader = csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8")), delimiter="\t")
        rows += [{"id": f"afrimgsm-{split}-{i}", "text": r["question"]} for i, r in enumerate(reader)]
    save(rows, out / "afrimgsm" / f"{lang}.jsonl")

rows = []
for level in ["low", "medium", "high", "top"]:
    ds = load_dataset("tum-nlp/PluraMath", data_files=f"uz/{level}-00000-of-00001.parquet", split="train")
    rows += [{"id": r["id"], "text": r["question"]} for r in ds]
save(rows, out / "pluramath" / "uz.jsonl")

safety = Path("data/safety")
safety.mkdir(parents=True, exist_ok=True)
with urllib.request.urlopen("https://dsi.ut-capitole.fr/blacklists/download/adult.tar.gz") as r, \
        tarfile.open(fileobj=r, mode="r|gz") as tar:
    for member in tar:
        if member.name.endswith("adult/domains"):
            (safety / "ut1_adult_domains.txt").write_bytes(tar.extractfile(member).read())
            break
print(f"UT1 adult domains -> {safety / 'ut1_adult_domains.txt'}")
urllib.request.urlretrieve("https://raw.githubusercontent.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/"
                           "master/en", safety / "ldnoobw_en.txt")
print(f"LDNOOBW -> {safety / 'ldnoobw_en.txt'}")
