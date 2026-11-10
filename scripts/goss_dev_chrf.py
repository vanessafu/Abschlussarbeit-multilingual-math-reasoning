"""dev chrF++ per LoRA checkpoint of a zero-shot chat MT run (configs/train_mt_goss_*.yaml), without merging:
transformers + PEFT, the base model is loaded once (gpt-oss: dequantized to bf16) and each adapter is put on and
taken off. Training-curve diagnostic only (the final checkpoint is evaluated regardless).

    python scripts/goss_dev_chrf.py --config configs/train_mt_goss_all.yaml            # step 0 + all checkpoints
    python scripts/goss_dev_chrf.py --config ... --steps 0 2090 --n 20                 # subset

Prompt = training prompt (mmr.prompts.mt_zeroshot_messages + chat template, model.chat_template_kwargs);
greedy; hypothesis = the final-channel text (gpt-oss: a base model that reasons first and never writes a final
message within --max_new_tokens gets an empty hypothesis, counted in empty_rate).
Writes <output_dir>/dev_chrf.json {step: {lang: chrF++, ..., "mean", "empty_rate"}} and
<output_dir>/dev_chrf/<step>/<lang>.jsonl; steps already in dev_chrf.json are skipped.
"""
import argparse
import json
import re
from pathlib import Path

import sacrebleu
import torch
from transformers import AutoTokenizer

from mmr.prompts import chat, mt_zeroshot_messages
from mmr.scoring import split_harmony
from mmr.train import load_base, read_rows
from mmr.utils import load_config, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--steps", nargs="*", type=int, help="default: 0 (base) + every checkpoint-<N>")
p.add_argument("--n", type=int, help="sentences per language (default: dev.n)")
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--max_new_tokens", type=int, default=512)
args = p.parse_args()
cfg = load_config(args.config, [])
out = Path(cfg["output_dir"])
n = args.n or cfg["dev"]["n"]
kw = cfg["model"].get("chat_template_kwargs") or {}

ckpts = {int(m.group(1)): d for d in out.glob("checkpoint-*") if (m := re.fullmatch(r"checkpoint-(\d+)", d.name))}
steps = args.steps if args.steps is not None else [0] + sorted(ckpts)
res_path = out / "dev_chrf.json"
results = json.loads(res_path.read_text()) if res_path.exists() else {}
steps = [s for s in steps if str(s) not in results]
if not steps:
    raise SystemExit(f"nothing to do: {res_path}")

tok = AutoTokenizer.from_pretrained(cfg["model"]["path"], padding_side="left")
sets = []
for d in cfg["dev"]["sets"]:
    rows = [r for r in read_rows(d["path"]) if r[d["src_col"]].strip()][:n]
    prompts = [chat(mt_zeroshot_messages(r[d["src_col"]].strip(), d["src_name"], d["tgt_name"]), tok, **kw)
               for r in rows]
    sets.append((d["name"], rows, prompts, [r[d["tgt_col"]].strip() for r in rows], d))

base = load_base(cfg["model"]["path"]).to("cuda").eval()
model = base


def translate(prompts: list[str]) -> tuple[list[str], list[str]]:
    hyps, raws = [], []
    for i in range(0, len(prompts), args.batch_size):
        batch = tok(prompts[i:i + args.batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for t in tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=False):
            t = t.replace(tok.pad_token, "")
            raws.append(t)
            hyps.append((split_harmony(t)[1] or "").split("\n")[0].strip())
    return hyps, raws


for step in steps:
    if step:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, str(ckpts[step])).eval()
    res, empty = {}, []
    for name, rows, prompts, refs, d in sets:
        hyps, raws = translate(prompts)
        res[name] = round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2)
        empty += [not h for h in hyps]
        write_jsonl([{"src": r[d["src_col"]], "ref": ref, "hyp": h, "raw": raw}
                     for r, ref, h, raw in zip(rows, refs, hyps, raws)], out / "dev_chrf" / str(step) / f"{name}.jsonl")
    res["mean"] = round(sum(res[s[0]] for s in sets) / len(sets), 2)
    res["empty_rate"] = round(sum(empty) / len(empty), 3)
    results[str(step)] = res
    res_path.write_text(json.dumps(dict(sorted(results.items(), key=lambda kv: int(kv[0]))), indent=2))
    print(f"step {step}: {res}", flush=True)
    if step:
        base = model.unload()  # adapter off again
        model = base
