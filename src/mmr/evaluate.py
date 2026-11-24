"""Evaluate a (base or fine-tuned) model: every prompt version x every language.

    python -m mmr.evaluate --config configs/eval_baseline.yaml
    python -m mmr.evaluate --config configs/eval_baseline.yaml --set data.limit=3 backend=hf
    python -m mmr.evaluate --config configs/eval_baseline.yaml \
        --set model.path=outputs/checkpoints/mt_vi-zh run_name=mt_vi-zh
    # instruct model: few-shot examples in the system turn, the problem in the user turn
    # (mmr.prompts.build_math_chat_prompt), the model answers as the assistant; model.chat_user=task: the user turn
    # states the task ("Solve ... Do not translate it ...") instead of only naming the problem language
    python -m mmr.evaluate --config configs/eval_baseline.yaml --set model.chat_template=true ...
    # Qwen3 thinking mode: model.think=true (strict = the answer after </think>; robust falls back to the
    # reasoning only if the model closed nothing but was not cut off), chat_template_kwargs.enable_thinking=true
    # for the hybrid models; sampling as recommended by Qwen: temperature 0.6, top_p 0.95, generation.top_k=20

Outputs: outputs/eval/<run_name>/
    config.yaml                              resolved config (prompt_versions / languages: all done so far)
    summary.json                             accuracy per prompt version x language
    <prompt_version>/predictions_<lang>.jsonl

Translate-test (scripts/translate_test.py): data.question_lang {test lang: language of the text in that column},
e.g. {sw: en} when the sw column holds the English translation of the Swahili problem. The prompt and the answer
extraction / scoring then use that language; results stay under the test language (sw).

Re-running into an existing run directory only adds the (prompt version, language) pairs that are not in
its summary.json yet (e.g. a newly added prompt version); --set overwrite=true re-runs all listed pairs.
Other results in summary.json are always kept. Versions with a pivot instruction language (en / zh) run
on cfg["pivot_languages"][<instruction language>] if given, else on all languages.
"""

import argparse
import json
import time
from pathlib import Path

import yaml

from mmr.inference import load_backend
from mmr.prompts import PROMPT_VERSIONS, build_math_chat_prompt, build_math_prompt, stop_strings
from mmr.scoring import accuracy, extract_answer, extract_answer_robust, score, split_reasoning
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

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    pivot = cfg.get("pivot_languages") or {}
    todo = [(v, l) for v in cfg["prompt_versions"] for l in cfg["languages"]
            if l in pivot.get(PROMPT_VERSIONS[v].instruction_lang, cfg["languages"])
            and (cfg.get("overwrite") or l not in summary.get(v, {}))]
    if not todo:
        print(f"Nothing to do: all prompt versions x languages are in {summary_path}")
        return
    done = sorted({v for v in summary} - set(cfg["prompt_versions"]))
    if done:
        print(f"Keeping earlier results in {summary_path}: {done}")
    old_cfg = yaml.safe_load((out_dir / "config.yaml").read_text()) if summary else {}
    for key in ("prompt_versions", "languages"):  # config.yaml lists everything this run directory contains
        cfg[key] = list(dict.fromkeys(old_cfg.get(key, []) + cfg[key]))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    chat_tok = None
    if cfg["model"].get("chat_template"):
        from transformers import AutoTokenizer
        chat_tok = AutoTokenizer.from_pretrained(cfg["model"]["path"])
    backend = load_backend(cfg["backend"], cfg["model"]["path"], dtype=cfg["model"]["dtype"],
                           seed=gen["seed"], **cfg.get("backend_kwargs", {}))

    qlang = cfg["data"].get("question_lang") or {}
    for version_name, lang in todo:
        version = PROMPT_VERSIONS[version_name]
        plang = qlang.get(lang, lang)  # language of the question text (translate-test: the translation's)
        max_new_tokens = gen["max_new_tokens"]["cot" if version.cot else "direct"]
        if chat_tok is None:
            prompts = [build_math_prompt(ex[lang], version, plang) for ex in data]
        else:
            user = cfg["model"].get("chat_user", "plain")
            kw = cfg["model"].get("chat_template_kwargs") or {}  # gpt-oss: reasoning_effort
            prompts = [build_math_chat_prompt(ex[lang], version, plang, chat_tok, user, **kw) for ex in data]
        t0 = time.time()
        completions, truncated = backend.generate(prompts, max_new_tokens, gen["temperature"], gen["top_p"],
                                                  stop=stop_strings(version, plang), top_k=gen.get("top_k", -1),
                                                  skip_special_tokens=gen.get("skip_special_tokens", True))
        print(f"[{version_name} | {lang}] {len(prompts)} prompts in {time.time() - t0:.1f}s")

        records = []
        for ex, prompt, comp, trunc in zip(data, prompts, completions, truncated):
            # gpt-oss: strict = the final-channel answer only; robust falls back to the reasoning when the model
            # ended without a final message (not when it was cut off). Other models: final = whole completion.
            reasoning, final = split_reasoning(comp, cfg["model"].get("think", False))
            pred = extract_answer(final or "", version, plang)
            if final is None and trunc:
                robust, source = None, "none"
            else:
                robust, source = extract_answer_robust(final if final is not None else reasoning, version, plang, trunc)
            records.append({"id": ex["id"], "gold": ex["answer"], "pred": pred,
                            "pred_robust": robust, "pred_source": source, "truncated": trunc,
                            "has_final": final is not None,
                            "correct": score(pred, ex["answer"], cfg["metrics"], robust, plang),
                            "completion": comp, "prompt": prompt})
        write_jsonl(records, out_dir / version_name / f"predictions_{lang}.jsonl")
        summary.setdefault(version_name, {})[lang] = accuracy(records, cfg["metrics"])
        write_json(summary, summary_path)  # after every pair, so a crashed job keeps what it finished

    print_table(summary, cfg["languages"], cfg["metrics"])
    print(f"\nSaved to {out_dir}")


def print_table(summary: dict, langs: list[str], metrics: list[str]) -> None:
    for m in metrics:
        print(f"\n== accuracy ({m}) ==")
        print(f"{'prompt version':<26}" + "".join(f"{l:>8}" for l in langs))
        for version_name, res in summary.items():
            print(f"{version_name:<26}" + "".join(f"{res[l][f'acc_{m}']:>8.3f}" if l in res else f"{'-':>8}"
                                                  for l in langs))


if __name__ == "__main__":
    main()
