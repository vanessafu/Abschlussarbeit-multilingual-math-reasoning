"""Checkpoint selection for MT LoRA: chrF++ (X -> en) on dev v1 for every checkpoint-*/ of a run, then the best
one (mean over languages) is merged into the base model for the final devtest / MGSM evaluation.

    python scripts/select_mt_checkpoint.py --config configs/train_mt_v1_all.yaml
    -> <output_dir>/dev_chrf.json                   {"0": {lang: chrF++, ..., "mean": ...}, "200": ..., "best": step}
    -> <output_dir>/dev_chrf/<step>/<lang>.jsonl     translations
    -> <output_dir>/<base>-<run>/                    best checkpoint merged (printed as "MERGED=<dir>")

Same prompt (chat template if model.chat_template) and scoring as scripts/flores_coverage.py: 5-shot, the first 5 dev rows are the demonstrations and
are not scored, greedy, stop at "\\n", corpus chrF++. Step 0 = the base model without adapter (reference only, not
selectable). One vLLM engine; the adapters are swapped in as LoRA requests. Steps already in dev_chrf.json are
skipped, so the script can be rerun after a crash.
Dev sets: cfg["dev"] = a directory with <FLORES code>.jsonl per training language (X -> English), or
cfg["dev_sets"] = [{name, path, src_name, tgt_name[, src_col, tgt_col, n]}] (e.g. hsb -> de; n = rows used,
including the 5 demonstrations).
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from sacrebleu.metrics import CHRF

sys.path.insert(0, str(Path(__file__).parent))
from flores_coverage import translate  # noqa: E402
from mmr.prompts import FLORES_LANGS  # noqa: E402
from mmr.train import merge_lora  # noqa: E402
from mmr.utils import read_jsonl, write_jsonl  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", required=True, help="the training config (output_dir, model.path, dev, data langs)")
p.add_argument("--shots", type=int, default=5)
p.add_argument("--max-tokens", type=int, default=256)
p.add_argument("--no-merge", action="store_true")
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))
run, base = Path(cfg["output_dir"]), cfg["model"]["path"]
langs = list(dict.fromkeys(d.get("lang") for d in cfg["data"]))
ckpts = sorted(run.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
if not ckpts:
    raise SystemExit(f"No checkpoint-* in {run}")
res_path = run / "dev_chrf.json"
results = json.loads(res_path.read_text()) if res_path.exists() else {}
todo = [(0, None)] * ("0" not in results) + [(int(c.name.split("-")[1]), c) for c in ckpts
                                            if c.name.split("-")[1] not in results]

if todo:
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    rank = json.loads((ckpts[0] / "adapter_config.json").read_text())["r"]
    llm = LLM(model=base, dtype="bfloat16", seed=42, enable_lora=True, max_lora_rank=rank, max_loras=1,
              max_model_len=4096)
    chrf = CHRF(word_order=2)
    chat_tok = None
    if cfg["model"].get("chat_template"):  # instruct model: same chat prompt as in training
        from transformers import AutoTokenizer
        chat_tok = AutoTokenizer.from_pretrained(base)
    if cfg.get("dev_sets"):
        dev = {}
        for d in cfg["dev_sets"]:
            sc, tc = d.get("src_col", "src"), d.get("tgt_col", "tgt")
            rows = [{"id": r.get("id", r.get("sent_id", i)), "src": r[sc], "tgt": r[tc]}
                    for i, r in enumerate(read_jsonl(d["path"]))][: d.get("n")]
            dev[d["name"]] = (rows, d["src_name"], d.get("tgt_name", "English"))
    else:
        dev = {lang: (read_jsonl(Path(cfg["dev"]) / f"{lang}.jsonl"), FLORES_LANGS[lang], "English") for lang in langs}
    for step, ckpt in todo:
        lora = LoRARequest(f"step{step}", step, str(ckpt)) if ckpt else None
        scores = {}
        for lang, (rows, src_name, tgt_name) in dev.items():
            shots = [(r["src"], r["tgt"]) for r in rows[:args.shots]]
            test = rows[args.shots:]
            hyps = translate(llm, src_name, [r["src"] for r in test], shots, args.max_tokens, lora,
                             chat_tok, tgt_name)
            refs = [r["tgt"] for r in test]
            scores[lang] = round(chrf.corpus_score(hyps, [refs]).score, 2)
            write_jsonl([{"id": r["id"], "src": r["src"], "hyp": h, "ref": r["tgt"]} for r, h in zip(test, hyps)],
                        run / "dev_chrf" / str(step) / f"{lang}.jsonl")
        scores["mean"] = round(sum(scores.values()) / len(scores), 2)
        results[str(step)] = scores
        print(f"step {step}: {scores}", flush=True)
        res_path.write_text(json.dumps(results, indent=2))

steps = sorted((int(s) for s in results if s.isdigit()), key=int)
best = max((s for s in steps if s > 0), key=lambda s: results[str(s)]["mean"])
results["best"] = best
res_path.write_text(json.dumps(results, indent=2))

langs = [k for k in results[str(steps[0])] if k != "mean"]
print(f"\n{'step':>6} " + " ".join(f"{l:>9}" for l in langs) + f" {'mean':>7}")
for s in steps:
    r = results[str(s)]
    print(f"{s:>6} " + " ".join(f"{r[l]:9.2f}" for l in langs) + f" {r['mean']:7.2f}" + ("  <- best" if s == best else ""))

out = run / f"{Path(base).name}-{run.name}"
if not args.no_merge:
    merge_lora(base, str(run / f"checkpoint-{best}"), str(out))
    (out / "selected_checkpoint.txt").write_text(f"checkpoint-{best} (dev chrF++ mean {results[str(best)]['mean']})\n")
print(f"MERGED={out}", flush=True)  # marker line: vLLM logs to stdout at shutdown, so "last line" is not reliable
