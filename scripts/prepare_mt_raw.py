"""Raw MT training data from the human-translated sources, in the format of scripts/download_nllb.py:

    python scripts/prepare_mt_raw.py
    -> data/train/MT/v1/raw/smolsent/{hau_Latn,swh_Latn}.jsonl   SMOL sentences (data/smol/smolsent/en_{ha,sw}.jsonl)
    -> data/train/MT/v1/raw/smoldoc/{hau_Latn,swh_Latn}.jsonl    SMOL documents, one paragraph per row, "doc": true
    -> data/train/MT/v1/raw/mafand/{hau_Latn,swh_Latn}.jsonl     MAFAND-MT train (data/masakhane, scripts/download_mafand.py)

Row: {"id", "src": <X>, "tgt": <English>[, "doc": true]}. SMOL has no Uzbek, MAFAND neither: uzn is NLLB only.
A SMOL document is a list of aligned sentences with separators (" ", "\\n", "\\n\\n", "\\n  * "); the sentences are
joined with a space into one paragraph per side, so it fits the one-line "Hausa: ...\\nEnglish: ..." prompt.
"""

import json
from pathlib import Path

from mmr.utils import read_jsonl, write_jsonl

OUT = Path("data/train/MT/v1/raw")
LANGS = {"hau_Latn": ("ha", "hau"), "swh_Latn": ("sw", "swa")}  # FLORES code -> (SMOL code, MAFAND code)


def paragraph(sentences):
    return " ".join(" ".join(s.split()) for s in sentences if s.strip())


for lang, (smol, mafand) in LANGS.items():
    sent = [{"id": f"smolsent-{r['id']}", "src": r["trg"], "tgt": r["src"]}
            for r in read_jsonl(f"data/smol/smolsent/en_{smol}.jsonl")]
    doc = []
    for r in read_jsonl(f"data/smol/smoldoc/en_{smol}.jsonl"):
        assert len(r["srcs"]) == len(r["trgs"]), r["id"]
        doc.append({"id": f"smoldoc-{r['id']}", "src": paragraph(r["trgs"]), "tgt": paragraph(r["srcs"]), "doc": True})
    maf = [{"id": f"mafand-{i}", "src": r["translation"][mafand], "tgt": r["translation"]["en"]}
           for i, r in enumerate(read_jsonl(f"data/masakhane/en-{mafand}/train.jsonl"))]
    for origin, rows in [("smolsent", sent), ("smoldoc", doc), ("mafand", maf)]:
        write_jsonl(rows, OUT / origin / f"{lang}.jsonl")
        print(f"{origin:9s} {lang}: {len(rows)}")
print(json.dumps(doc[0], ensure_ascii=False)[:600])
