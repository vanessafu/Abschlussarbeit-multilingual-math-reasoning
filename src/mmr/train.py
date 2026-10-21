"""SFT training. Currently: MT from a low-resource language into a pivot language.

    accelerate launch -m mmr.train --config configs/train_mt_vi-zh.yaml
"""

import argparse

from mmr.prompts import build_mt_example
from mmr.utils import load_config, read_jsonl, set_seed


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

    examples = []
    for d in cfg["data"]:
        rows = read_jsonl(d["path"])[: d.get("limit")]
        examples += [build_mt_example(r["src"], r["tgt"], d["src_lang"], d["tgt_lang"]) for r in rows]
    train_ds = Dataset.from_list(examples).shuffle(seed=cfg["seed"])

    trainer = SFTTrainer(
        model=cfg["model"]["path"],
        args=SFTConfig(output_dir=cfg["output_dir"], completion_only_loss=True,  # loss on translation only
                       seed=cfg["seed"], **cfg["training"]),
        train_dataset=train_ds,
        processing_class=tok,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]) if cfg.get("lora") else None,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])


if __name__ == "__main__":
    main()
