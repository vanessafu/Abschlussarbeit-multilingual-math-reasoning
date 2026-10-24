# Abschlussarbeit: Multilingual Math Reasoning

Research question: is weak math reasoning in mid/low-resource languages (vi, uk) partly a
*language understanding* problem? Does MT fine-tuning from a low-resource language into a related
high-resource pivot (en / zh / de) improve math reasoning in the low-resource language?

Base model: `Qwen/Qwen3-1.7B-Base`. Test set: MCLM `m-imo`.

## Layout

```
configs/
  eval_baseline.yaml     # ALL settings of one eval run (model, langs, prompt versions, metrics, decoding)
  train_mt_vi-zh.yaml    # ALL settings of one training run
src/mmr/
  prompts/               # all prompt text + MT template (__init__.py: version registry, build_math_prompt)
    prompt_v1_base_zeroshot.py   # prompt set v1: zero-shot instructions
    prompt_v2_base_fewshot.py    # prompt set v2: two-shot instructions + examples
    utils.py                     # shared: language names, answer labels, placeholder filling
  scoring.py             # answer extraction + metrics (EM; register more in METRICS)
  inference.py           # vLLM / HF generation backends
  evaluate.py            # eval entry point
  train.py               # training entry point
  utils.py               # config loading (+ --set overrides), jsonl io, seeding
scripts/
  prepare_mclm.py        # download MCLM -> data/test/m-imo.jsonl
  prepare_benchmax_math.py  # download BenchMAX_Math (MGSM) -> data/test/benchmax-math/benchmax-math.jsonl
  eval.sh, train_mt.sh
tests/
outputs/eval/<run_name>/ # config.yaml, summary.json, <prompt_version>/predictions_<lang>.jsonl
                         # baselines: outputs/eval/baselines/<prompt set>/<model>__<test file>/
```

## Prompt versions

Named `<set>-<instruction>_<variant>` (`src/mmr/prompts/`), e.g. `v1-native_cot_boxed`, `v2-en_direct`:

* set: `v1` zero-shot ([docs/prompt-base-version1.md](docs/prompt-base-version1.md)), `v2` two-shot with the
  solution in the problem language ([docs/prompt-v2-base-few-shot.md](docs/prompt-v2-base-few-shot.md))
* instruction: `native` (test language), `en` ("Solve the following Vietnamese math problem"), `zh` (Chinese
  pivot instruction, Vietnamese only)
* variant: `direct`, `cot` (answer after `Final answer:`), `direct_boxed`, `cot_boxed`

The docs are generated: `python scripts/write_prompt_docs.py` after changing a prompt.

## Usage

```bash
pip install -e ".[vllm,train,dev]"
huggingface-cli login
python scripts/prepare_mclm.py                 # then inspect / edit data/test/m-imo.jsonl
pytest tests

scripts/eval.sh configs/eval_baseline.yaml --set data.limit=3     # smoke test
scripts/eval.sh configs/eval_baseline.yaml                        # full baseline

# override anything without editing the config:
scripts/eval.sh configs/eval_baseline.yaml --set "prompt_versions=[v1-native_cot_boxed]" generation.max_new_tokens.cot=2048

# MT training, then eval the checkpoint with the same eval config
scripts/train_mt.sh configs/train_mt_vi-zh.yaml
scripts/eval.sh configs/eval_baseline.yaml --set model.path=outputs/checkpoints/mt_vi-zh run_name=mt_vi-zh
```
