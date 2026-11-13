"""Re-score existing eval runs with the current mmr.scoring (no GPU): adds pred_robust / pred_source /
truncated and the "<metric>_robust" metrics to every predictions_<lang>.jsonl, then rewrites summary.json
and adds the robust metrics to config.yaml.

    python scripts/rescore_predictions.py outputs/eval/mt_lora_4b outputs/eval/polymath_4b outputs/eval/baselines/v7

Each argument is a run directory (has summary.json) or a directory searched recursively for them.
Strict metrics are recomputed too and must equal the stored values (checked, a mismatch is reported).
truncated: runs written before evaluate.py stored it are judged by token count (>= max_new_tokens - 2,
as mmr.analysis), with --tokenizer (all Qwen3 models share one vocabulary).
"""

import argparse
import json
import os
from pathlib import Path

import yaml
from transformers import AutoTokenizer

from mmr.prompts import PROMPT_VERSIONS
from mmr.scoring import accuracy, extract_answer, extract_answer_robust, score
from mmr.utils import read_jsonl, write_json, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("dirs", nargs="+")
p.add_argument("--tokenizer", default=str(Path(os.environ.get("MMR_MODEL_ROOT", Path(os.environ.get("WORK", Path.home())) / "mmr" / "models"))
                                          / "Qwen3-4B-Base"))
p.add_argument("--dry-run", action="store_true", help="report changes, write nothing")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
runs = sorted({s.parent for d in args.dirs for s in Path(d).rglob("summary.json")})
for run in runs:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    strict = [m for m in cfg["metrics"] if not m.endswith("_robust")]
    metrics = strict + [f"{m}_robust" for m in strict if m in ("math_verify", "em")]
    summary = json.loads((run / "summary.json").read_text())
    mismatch, gained = 0, 0
    for version_name, per_lang in summary.items():
        version = PROMPT_VERSIONS[version_name]
        budget = cfg["generation"]["max_new_tokens"]["cot" if version.cot else "direct"]
        for lang in per_lang:
            path = run / version_name / f"predictions_{lang}.jsonl"
            records = read_jsonl(path)
            for r in records:
                comp = r["completion"]
                if "truncated" not in r:
                    r["truncated"] = len(tok(comp, add_special_tokens=False)["input_ids"]) >= budget - 2
                pred = extract_answer(comp, version, lang)
                r["pred_robust"], r["pred_source"] = extract_answer_robust(comp, version, lang, r["truncated"])
                new = score(pred, r["gold"], metrics, r["pred_robust"], lang)
                mismatch += pred != r["pred"] or any(new[m] != r["correct"].get(m, new[m]) for m in strict)
                gained += sum(new[f"{m}_robust"] and not new[m] for m in strict if f"{m}_robust" in new)
                r["pred"], r["correct"] = pred, new
            if not args.dry_run:
                write_jsonl(records, path)
            per_lang[lang] = accuracy(records, metrics)
    print(f"{run}: {sum(len(v) for v in summary.values())} cells, robust-only correct: {gained}"
          + (f", STRICT MISMATCH in {mismatch} rows" if mismatch else ""))
    if not args.dry_run:
        write_json(summary, run / "summary.json")
        cfg["metrics"] = metrics
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
