"""Evaluate a (base or fine-tuned) model: every prompt version x every language.

    python -m mmr.evaluate --config configs/eval_baseline.yaml
    python -m mmr.evaluate --config configs/eval_baseline.yaml --set data.limit=3 backend=hf
    python -m mmr.evaluate --config configs/eval_baseline.yaml \
        --set model.path=outputs/checkpoints/mt_vi-zh run_name=mt_vi-zh

Outputs: outputs/eval/<run_name>/
    config.yaml                              resolved config of this run
    summary.json                             accuracy per prompt version x language
    <prompt_version>/predictions_<lang>.jsonl
"""

import argparse
import time
from pathlib import Path

import yaml

from mmr.inference import load_backend
from mmr.prompts import PROMPT_VERSIONS, build_math_prompt, stop_strings
from mmr.scoring import accuracy, extract_answer, score
from mmr.utils import load_config, read_jsonl, set_seed, write_json, write_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)

    gen = cfg["generation"]
    set_seed(gen["seed"])
    out_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    data = read_jsonl(cfg["data"]["test_file"])
    skipped = [ex["id"] for ex in data if ex.get("answer") is None]
    if skipped:
        print(f"Skipping {len(skipped)} problems without a gold answer: {skipped}")
    data = [ex for ex in data if ex.get("answer") is not None][: cfg["data"].get("limit")]
    missing_langs = [l for l in cfg["languages"] if l not in data[0]]
    if missing_langs:  # e.g. BenchMAX has no uk
        print(f"Skipping languages not in {cfg['data']['test_file']}: {missing_langs}")
        cfg["languages"] = [l for l in cfg["languages"] if l not in missing_langs]
    for v in cfg["prompt_versions"]:
        if v not in PROMPT_VERSIONS:
            raise SystemExit(f"Unknown prompt version {v!r}; choose from {list(PROMPT_VERSIONS)}")
    backend = load_backend(cfg["backend"], cfg["model"]["path"], dtype=cfg["model"]["dtype"],
                           seed=gen["seed"], **cfg.get("backend_kwargs", {}))

    summary = {}
    for version_name in cfg["prompt_versions"]:
        version = PROMPT_VERSIONS[version_name]
        max_new_tokens = gen["max_new_tokens"]["cot" if version.cot else "direct"]
        summary[version_name] = {}
        for lang in cfg["languages"]:
            prompts = [build_math_prompt(ex[lang], version, lang) for ex in data]
            t0 = time.time()
            completions = backend.generate(prompts, max_new_tokens, gen["temperature"], gen["top_p"],
                                           stop=stop_strings(version, lang))
            print(f"[{version_name} | {lang}] {len(prompts)} prompts in {time.time() - t0:.1f}s")

            records = []
            for ex, prompt, comp in zip(data, prompts, completions):
                pred = extract_answer(comp, version, lang)
                records.append({"id": ex["id"], "gold": ex["answer"], "pred": pred,
                                "correct": score(pred, ex["answer"], cfg["metrics"]),
                                "completion": comp, "prompt": prompt})
            write_jsonl(records, out_dir / version_name / f"predictions_{lang}.jsonl")
            summary[version_name][lang] = accuracy(records, cfg["metrics"])

    write_json(summary, out_dir / "summary.json")
    print_table(summary, cfg["languages"], cfg["metrics"])
    print(f"\nSaved to {out_dir}")


def print_table(summary: dict, langs: list[str], metrics: list[str]) -> None:
    for m in metrics:
        print(f"\n== accuracy ({m}) ==")
        print(f"{'prompt version':<26}" + "".join(f"{l:>8}" for l in langs))
        for version_name, res in summary.items():
            print(f"{version_name:<26}" + "".join(f"{res[l][f'acc_{m}']:>8.3f}" for l in langs))


if __name__ == "__main__":
    main()
