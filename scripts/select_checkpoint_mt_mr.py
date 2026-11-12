"""Checkpoint selection for MT LoRA on a Qwen3 hybrid model (configs/train_mt_v3_8b_*.yaml): every checkpoint-*/
(and step 0 = the base model, reference only) gets
    dev chrF++   zero-shot chat MT as in training (mmr.prompts.mt_zeroshot_messages, model.chat_template_kwargs, i.e.
                 non-thinking), greedy, first line of the output, corpus chrF++ per dev_sets entry
    dev MR       data/dev/MR/mgsm_dev.jsonl (MGSM 125-249, not in PolyMath) in en de sw uzn, exactly as the PolyMath
                 eval: prompt c1-native_cot_boxed, thinking mode, temperature 0.6 / top_p 0.95 / top_k 20, the same
                 per-request seeds at every step (less noise between steps), strict = \\boxed after </think>
                 (math_verify, or as a normalized number: "36,00" = 36); also the format rates (no </think>, truncated, no \\boxed)
and the best checkpoint by
    score = chrf_weight * mean chrF++ + mr_weight * mean dev MR accuracy (in %)   (cfg["selection"], default 1 / 1)
is merged into the base model.

    python scripts/select_checkpoint_mt_mr.py --config configs/train_mt_v3_8b_all.yaml
    -> <output_dir>/dev_scores.json            {step: {"chrf": {lang, mean}, "mr": {lang, mean}, "format": ..., "score"}, "best"}
    -> <output_dir>/dev/<step>/{mt,mr}_<lang>.jsonl
    -> <output_dir>/<base>-<run>/              merged best checkpoint ("MERGED=<dir>")
One vLLM engine, the adapters are swapped in as LoRA requests. Steps already in dev_scores.json are skipped.
"""
import argparse
import json
from pathlib import Path

import yaml
from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer

from mmr.prompts import PROMPT_VERSIONS, build_math_chat_prompt, chat, mt_zeroshot_messages
from mmr.scoring import extract_answer, score, split_reasoning
from mmr.train import merge_lora, read_rows
from mmr.utils import read_jsonl, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--mr_file", default="data/dev/MR/mgsm_dev.jsonl")
p.add_argument("--mr_langs", nargs="*", default=["en", "de", "sw", "uzn"])
p.add_argument("--mr_max_tokens", type=int, default=8192)
p.add_argument("--mt_max_tokens", type=int, default=512)
p.add_argument("--no-merge", action="store_true")
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))
run, base = Path(cfg["output_dir"]), cfg["model"]["path"]
kw = cfg["model"].get("chat_template_kwargs") or {}
weights = {"chrf_weight": 1.0, "mr_weight": 1.0, **(cfg.get("selection") or {})}
ckpts = sorted(run.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
if not ckpts:
    raise SystemExit(f"No checkpoint-* in {run}")
res_path = run / "dev_scores.json"
results = json.loads(res_path.read_text()) if res_path.exists() else {}
todo = [(0, None)] * ("0" not in results) + [(int(c.name.split("-")[1]), c) for c in ckpts
                                            if c.name.split("-")[1] not in results]

if todo:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(base)
    rank = json.loads((ckpts[0] / "adapter_config.json").read_text())["r"]
    llm = LLM(model=base, dtype="bfloat16", seed=42, enable_lora=True, max_lora_rank=rank, max_loras=1,
              max_model_len=args.mr_max_tokens + 2048, gpu_memory_utilization=0.9)
    chrf = CHRF(word_order=2)

    mt_sets = []
    for d in cfg["dev_sets"]:
        sc, tc = d.get("src_col", "src"), d.get("tgt_col", "tgt")
        rows = [r for r in read_rows(d["path"]) if r[sc].strip()][: d.get("n")]
        prompts = [chat(mt_zeroshot_messages(r[sc].strip(), d["src_name"], d["tgt_name"]), tok, **kw) for r in rows]
        mt_sets.append((d["name"], [r[sc] for r in rows], [r[tc].strip() for r in rows], prompts))
    mr_rows = read_jsonl(args.mr_file)
    version = PROMPT_VERSIONS["c1-native_cot_boxed"]
    mr_prompts = {l: [build_math_chat_prompt(r[l], version, l, tok, "plain", enable_thinking=True) for r in mr_rows]
                  for l in args.mr_langs}

    for step, ckpt in todo:
        lora = LoRARequest(f"step{step}", step, str(ckpt)) if ckpt else None
        out = run / "dev" / str(step)
        res = {"chrf": {}, "mr": {}, "format": {}}
        for name, srcs, refs, prompts in mt_sets:
            gens = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.mt_max_tokens), lora_request=lora)
            hyps = [(g.outputs[0].text.strip().split("\n") or [""])[0].strip() for g in gens]
            res["chrf"][name] = round(chrf.corpus_score(hyps, [refs]).score, 2)
            write_jsonl([{"src": s, "ref": r, "hyp": h} for s, r, h in zip(srcs, refs, hyps)], out / f"mt_{name}.jsonl")
        for l, prompts in mr_prompts.items():
            params = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.mr_max_tokens, seed=i)
                      for i in range(len(prompts))]
            gens = llm.generate(prompts, params, lora_request=lora)
            recs = []
            for r, g in zip(mr_rows, gens):
                comp, trunc = g.outputs[0].text, g.outputs[0].finish_reason == "length"
                _, final = split_reasoning(comp, think=True)
                pred = extract_answer(final or "", version, l)
                recs.append({"id": r["id"], "gold": r["answer"], "pred": pred, "truncated": trunc,
                             "has_final": final is not None,
                             "correct": score(pred, r["answer"], ["math_verify_robust"], pred, l)["math_verify_robust"],
                             "completion": comp})
            n = len(recs)
            res["mr"][l] = round(100 * sum(x["correct"] for x in recs) / n, 2)
            res["format"][l] = {"no_think_close": round(sum(not x["has_final"] for x in recs) / n, 3),
                                "truncated": round(sum(x["truncated"] for x in recs) / n, 3),
                                "no_boxed": round(sum(x["pred"] is None for x in recs) / n, 3)}
            write_jsonl(recs, out / f"mr_{l}.jsonl")
        for k in ("chrf", "mr"):
            res[k]["mean"] = round(sum(res[k].values()) / len(res[k]), 2)
        res["score"] = round(weights["chrf_weight"] * res["chrf"]["mean"] + weights["mr_weight"] * res["mr"]["mean"], 2)
        results[str(step)] = res
        print(f"step {step}: chrF++ {res['chrf']} | MR {res['mr']} | score {res['score']}", flush=True)
        res_path.write_text(json.dumps(results, indent=2))

steps = sorted(int(s) for s in results if s.isdigit())
best = max((s for s in steps if s > 0), key=lambda s: results[str(s)]["score"])
results["best"] = best
res_path.write_text(json.dumps(results, indent=2))
print(f"\n{'step':>6} {'chrF++':>8} {'MR':>7} {'score':>8}  MR per lang / format (no </think> max)")
for s in steps:
    r = results[str(s)]
    fmt = max(v["no_think_close"] for v in r["format"].values())
    print(f"{s:>6} {r['chrf']['mean']:8.2f} {r['mr']['mean']:7.2f} {r['score']:8.2f}  "
          + " ".join(f"{l}={v}" for l, v in r["mr"].items() if l != "mean") + f"  {fmt:.3f}"
          + ("  <- best" if s == best else ""))

out = run / f"{Path(base).name}-{run.name}"
if not args.no_merge:
    merge_lora(base, str(run / f"checkpoint-{best}"), str(out))
    r = results[str(best)]
    (out / "selected_checkpoint.txt").write_text(
        f"checkpoint-{best} (dev chrF++ mean {r['chrf']['mean']}, dev MR mean {r['mr']['mean']}, score {r['score']})\n")
print(f"MERGED={out}", flush=True)
