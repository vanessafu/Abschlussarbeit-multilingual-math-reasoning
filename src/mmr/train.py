"""SFT training. Currently: MT from a low-resource language into a pivot language.

    accelerate launch -m mmr.train --config configs/train_mt_vi-zh.yaml
    accelerate launch -m mmr.train --config configs/train_mt_v1_all.yaml   # LoRA, 5-shot X -> en (scripts/run_mt_lora.sh)

Data files: {"src", "tgt"} rows. Per file either
    {path, src_lang, tgt_lang}   instruction template MT_TEMPLATE (zero-shot)
    {path, lang | src_name, shots: 5[, tgt_name, src_col, tgt_col, sample]}
                                 few-shot X -> English (or tgt_name) as in the FLORES+ chrF++ eval (build_mt_fewshot_prompt;
                                 lang = FLORES+ code, e.g. hau_Latn); the demonstrations of each row are drawn at
                                 random from the sentence rows of the same file (not "doc" rows: SMOL documents
                                 are long paragraphs), never the row itself
Loss on the completion (translation) only. Rows longer than training.max_length are dropped, not truncated (the
translation would be cut). With save_strategy "steps", the final step is saved as a checkpoint too, so
scripts/select_mt_checkpoint.py can pick among all of them.
    {path, src_col, tgt_col, src_name, tgt_name, format: zeroshot_chat}
                                 zero-shot chat MT (mmr.prompts.mt_zeroshot_messages: system "You are a good
                                 translator." + one user turn), .jsonl or .csv (columns src_col / tgt_col); the
                                 completion is what the chat template writes for the assistant (gpt-oss: final
                                 channel only, no analysis); model.chat_template_kwargs go to the template
                                 (Qwen3 hybrid: enable_thinking: false -> the empty <think></think> block is in the
                                 prompt, so the loss covers only the translation, not the skipped reasoning)
    {path, format: prompt_completion[, sample, limit]}
                                 ready-made {"prompt", "completion"} rows, e.g. the self-distilled math replay
                                 (scripts/generate_replay.py); sample: N = a random N rows (seed 0)
lora.layers_to_transform: a list of layer indices, {bottom: B, top: T} = the first B and the last T layers (layer
ablation, configs/ablation/), or "outer_quarters" = the bottom and the top n // 4 layers
(n = num_hidden_layers from the model config), the middle half gets no adapter (configs/train_mt_v1_outer.yaml),
or "middle_half" = the complement, only the middle half (configs/train_mt_v1_middle.yaml).
lora.target_parameters (peft >= 0.17): parameters that are not nn.Linear, e.g. the fused MoE experts of gpt-oss
(mlp.experts.gate_up_proj / down_proj); restricted to the same layers as layers_to_transform.
model.dequantize_mxfp4: gpt-oss ships MXFP4 experts; dequantized to bf16 for training (eager attention: sinks).
"""

import argparse
import csv
import random
from pathlib import Path

from mmr.prompts import (FLORES_LANGS, build_mt_chat_prompt, build_mt_example, build_mt_fewshot_prompt,
                         chat_completion, mt_zeroshot_messages)
from mmr.utils import load_config, read_jsonl, set_seed


def read_rows(path: str) -> list[dict]:
    if path.endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return read_jsonl(path)


def mt_rows(d: dict) -> list[dict]:
    """{"src", "tgt"[, "doc"]} rows of a few-shot data entry: .jsonl or .csv, columns src_col / tgt_col (default
    src / tgt); sample: N = a random N rows (fixed seed 0; the v1 files are ordered by origin), then limit."""
    sc, tc = d.get("src_col", "src"), d.get("tgt_col", "tgt")
    rows = [{"src": r[sc], "tgt": r[tc], "doc": r.get("doc")} for r in read_rows(d["path"])
            if r[sc].strip() and r[tc].strip()]
    if d.get("sample") and len(rows) > d["sample"]:
        rows = random.Random(0).sample(rows, d["sample"])
    return rows[: d.get("limit")]


def mt_examples(d: dict, rng: random.Random, chat_tok=None, template_kwargs: dict | None = None) -> list[dict]:
    """chat_tok: instruct model (model.chat_template) -> chat prompt, completion = the translation
    (SFTTrainer appends the tokenizer's EOS, <|im_end|> for Qwen3 instruct)."""
    if d.get("format") == "prompt_completion":
        rows = read_jsonl(d["path"])
        if d.get("sample") and len(rows) > d["sample"]:
            rows = random.Random(0).sample(rows, d["sample"])
        return [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows[: d.get("limit")]]
    if d.get("format") == "zeroshot_chat":
        out = []
        for r in mt_rows(d):  # sample: N -> the same random N rows as the few-shot runs (v2) of the same file
            msgs = mt_zeroshot_messages(r["src"].strip(), d["src_name"], d["tgt_name"])
            prompt, completion = chat_completion(msgs, r["tgt"].strip(), chat_tok, **(template_kwargs or {}))
            if completion.endswith(chat_tok.eos_token + "\n"):  # Qwen: "...<|im_end|>\n"; SFTTrainer would
                completion = completion[:-1]                    # append a second <|im_end|> after the "\n"
            out.append({"prompt": prompt, "completion": completion})
        return out
    if not d.get("shots"):
        rows = read_jsonl(d["path"])[: d.get("limit")]
        return [build_mt_example(r["src"], r["tgt"], d["src_lang"], d["tgt_lang"]) for r in rows]
    rows = mt_rows(d)
    pool = [r for r in rows if not r.get("doc")]
    examples = []
    name, tgt_name = d.get("src_name") or FLORES_LANGS[d["lang"]], d.get("tgt_name", "English")
    for r in rows:
        shots = [(s["src"].strip(), s["tgt"].strip())
                 for s in [s for s in rng.sample(pool, d["shots"] + 1) if s is not r][: d["shots"]]]
        if chat_tok is None:
            examples.append({"prompt": build_mt_fewshot_prompt(r["src"].strip(), shots, name, tgt_name),
                             "completion": f" {r['tgt'].strip()}\n"})  # "\n" = the stop at inference
        else:
            examples.append({"prompt": build_mt_chat_prompt(r["src"].strip(), shots, name, chat_tok),
                             "completion": r["tgt"].strip()})
    return examples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model"]["path"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rng = random.Random(cfg["seed"])
    chat_tok = tok if cfg["model"].get("chat_template") else None
    kw = cfg["model"].get("chat_template_kwargs") or {}
    examples = [ex for d in cfg["data"] for ex in mt_examples(d, rng, chat_tok, kw)]
    max_len = cfg["training"]["max_length"]
    lengths = tok([ex["prompt"] + ex["completion"] for ex in examples])["input_ids"]
    kept = [ex for ex, ids in zip(examples, lengths) if len(ids) < max_len]  # < : room for EOS
    print(f"{len(kept)} training rows ({len(examples) - len(kept)} longer than {max_len} tokens dropped)")
    train_ds = Dataset.from_list(kept).shuffle(seed=cfg["seed"])

    model = cfg["model"]["path"]
    if cfg["model"].get("dequantize_mxfp4"):
        import torch
        from transformers import AutoModelForCausalLM, Mxfp4Config

        model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="eager",
                                                     quantization_config=Mxfp4Config(dequantize=True),
                                                     use_cache=False)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(output_dir=cfg["output_dir"], completion_only_loss=True,  # loss on translation only
                       seed=cfg["seed"], **cfg["training"]),
        train_dataset=train_ds,
        processing_class=tok,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **lora_kwargs(cfg)) if cfg.get("lora") else None,
    )
    trainer.train()
    import torch
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    last = Path(cfg["output_dir"]) / f"checkpoint-{trainer.state.global_step}"
    if cfg["training"].get("save_strategy") == "steps" and not last.exists():
        trainer.save_model(str(last))
    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])


def lora_kwargs(cfg: dict) -> dict:
    lora = dict(cfg["lora"])
    n_layers = None
    ltt = lora.get("layers_to_transform")
    if ltt in ("outer_quarters", "middle_half") or isinstance(ltt, dict):
        from transformers import AutoConfig

        n = AutoConfig.from_pretrained(cfg["model"]["path"]).num_hidden_layers
        k = n // 4
        if ltt == "outer_quarters":
            lora["layers_to_transform"] = list(range(k)) + list(range(n - k, n))
        elif ltt == "middle_half":
            lora["layers_to_transform"] = list(range(k, n - k))
        else:  # {bottom: B, top: T}: the first B (next to the embeddings) and the last T layers (layer ablation)
            b, t = int(ltt.get("bottom", 0)), int(ltt.get("top", 0))
            if b < 0 or t < 0 or b + t == 0 or b + t > n:
                raise SystemExit(f"layers_to_transform {ltt}: need 0 < bottom + top <= {n}")
            lora["layers_to_transform"] = list(range(b)) + list(range(n - t, n))
        frozen = sorted(set(range(n)) - set(lora["layers_to_transform"]))
        print(f"LoRA on layers {lora['layers_to_transform']} of {n}; layers {frozen} frozen")
    if lora.get("target_parameters") and lora.get("layers_to_transform") is not None:
        # layers_to_transform covers target_modules only: name the parameters of the chosen layers
        lora["target_parameters"] = [f"layers.{i}.{p}" for i in lora["layers_to_transform"]
                                     for p in lora["target_parameters"]]
    return lora


def load_base(base: str):
    """bf16 model for training / merging / HF generation; gpt-oss (MXFP4 config) dequantized to bf16."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    kw = {}
    q = getattr(AutoConfig.from_pretrained(base), "quantization_config", None)
    if q and (q.get("quant_method") if isinstance(q, dict) else getattr(q, "quant_method", None)) == "mxfp4":
        from transformers import Mxfp4Config
        kw = {"quantization_config": Mxfp4Config(dequantize=True), "attn_implementation": "eager"}
    return AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, **kw)


def merge_lora(base: str, adapter_dir: str, out_dir: str) -> None:
    """Base model + LoRA adapter -> one bf16 model in out_dir (evaluated by vLLM like any model). gpt-oss: saved
    unquantized (bf16 experts, no quantization_config)."""
    from peft import PeftModel
    from transformers import AutoTokenizer

    model = PeftModel.from_pretrained(load_base(base), adapter_dir).merge_and_unload()
    kw = {}
    if hasattr(model.config, "quantization_config"):
        del model.config.quantization_config
    if model.config.model_type == "gpt_oss":
        # transformers 5 would map the dequantized expert weights back to the MXFP4 checkpoint names
        # (*_blocks / *_scales) on save, which collapses them into one bogus key: keep the bf16 names
        kw["save_original_format"] = False
    model.save_pretrained(out_dir, **kw)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)


if __name__ == "__main__":
    main()
