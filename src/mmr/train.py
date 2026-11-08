"""SFT training. Currently: MT from a low-resource language into a pivot language.

    accelerate launch -m mmr.train --config configs/train_mt_vi-zh.yaml
    accelerate launch -m mmr.train --config configs/train_mt_v1_all.yaml   # LoRA, 5-shot X -> en (scripts/run_mt_lora.sh)

Data files: {"src", "tgt"} rows. Per file either
    {path, src_lang, tgt_lang}   instruction template MT_TEMPLATE (zero-shot)
    {path, lang, shots: 5}       few-shot X -> English as in the FLORES+ chrF++ eval (build_mt_fewshot_prompt;
                                 lang = FLORES+ code, e.g. hau_Latn); the demonstrations of each row are drawn at
                                 random from the sentence rows of the same file (not "doc" rows: SMOL documents
                                 are long paragraphs), never the row itself
Loss on the completion (translation) only. Rows longer than training.max_length are dropped, not truncated (the
translation would be cut). With save_strategy "steps", the final step is saved as a checkpoint too, so
scripts/select_mt_checkpoint.py can pick among all of them.
lora.layers_to_transform: a list of layer indices, or "outer_quarters" = the bottom and the top n // 4 layers
(n = num_hidden_layers from the model config), the middle half gets no adapter (configs/train_mt_v1_outer.yaml),
or "middle_half" = the complement, only the middle half (configs/train_mt_v1_middle.yaml).
"""

import argparse
import random
from pathlib import Path

from mmr.prompts import FLORES_LANGS, build_mt_example, build_mt_fewshot_prompt
from mmr.utils import load_config, read_jsonl, set_seed


def mt_examples(d: dict, rng: random.Random) -> list[dict]:
    rows = read_jsonl(d["path"])[: d.get("limit")]
    if not d.get("shots"):
        return [build_mt_example(r["src"], r["tgt"], d["src_lang"], d["tgt_lang"]) for r in rows]
    pool = [r for r in rows if not r.get("doc")]
    examples = []
    for r in rows:
        shots = [s for s in rng.sample(pool, d["shots"] + 1) if s is not r][: d["shots"]]
        examples.append({"prompt": build_mt_fewshot_prompt(r["src"].strip(), [(s["src"].strip(), s["tgt"].strip())
                                                                              for s in shots], FLORES_LANGS[d["lang"]]),
                         "completion": f" {r['tgt'].strip()}\n"})  # "\n" = the stop at inference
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
    examples = [ex for d in cfg["data"] for ex in mt_examples(d, rng)]
    max_len = cfg["training"]["max_length"]
    lengths = tok([ex["prompt"] + ex["completion"] for ex in examples])["input_ids"]
    kept = [ex for ex, ids in zip(examples, lengths) if len(ids) < max_len]  # < : room for EOS
    print(f"{len(kept)} training rows ({len(examples) - len(kept)} longer than {max_len} tokens dropped)")
    train_ds = Dataset.from_list(kept).shuffle(seed=cfg["seed"])

    trainer = SFTTrainer(
        model=cfg["model"]["path"],
        args=SFTConfig(output_dir=cfg["output_dir"], completion_only_loss=True,  # loss on translation only
                       seed=cfg["seed"], **cfg["training"]),
        train_dataset=train_ds,
        processing_class=tok,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **lora_kwargs(cfg)) if cfg.get("lora") else None,
    )
    trainer.train()
    last = Path(cfg["output_dir"]) / f"checkpoint-{trainer.state.global_step}"
    if cfg["training"].get("save_strategy") == "steps" and not last.exists():
        trainer.save_model(str(last))
    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])


def lora_kwargs(cfg: dict) -> dict:
    lora = dict(cfg["lora"])
    if lora.get("layers_to_transform") in ("outer_quarters", "middle_half"):
        from transformers import AutoConfig

        n = AutoConfig.from_pretrained(cfg["model"]["path"]).num_hidden_layers
        k = n // 4
        outer = list(range(k)) + list(range(n - k, n))
        if lora["layers_to_transform"] == "outer_quarters":
            lora["layers_to_transform"] = outer
        else:
            lora["layers_to_transform"] = list(range(k, n - k))
        frozen = sorted(set(range(n)) - set(lora["layers_to_transform"]))
        print(f"LoRA on layers {lora['layers_to_transform']} of {n}; layers {frozen} frozen")
    return lora


def merge_lora(base: str, adapter_dir: str, out_dir: str) -> None:
    """Base model + LoRA adapter -> one bf16 model in out_dir (evaluated by vLLM like any model)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)


if __name__ == "__main__":
    main()
