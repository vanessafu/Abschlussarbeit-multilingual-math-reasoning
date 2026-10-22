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
  prompts.py             # all prompt text: 5 eval prompt versions x 5 languages, MT template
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
```

## Prompt versions (zero-shot)

| version | instruction language | CoT | answer format |
|---|---|---|---|
| v1_native_direct | test language | no | plain |
| v2_native_cot_boxed | test language | yes | `\boxed{}` |
| v3_native_direct_boxed | test language | no | `\boxed{}` |
| v4_en_direct | English ("Solve the following Vietnamese math problem") | no | plain |
| v5_en_cot | English | yes | after `Final answer:` |

## Usage

```bash
pip install -e ".[vllm,train,dev]"
huggingface-cli login
python scripts/prepare_mclm.py                 # then inspect / edit data/test/m-imo.jsonl
pytest tests

scripts/eval.sh configs/eval_baseline.yaml --set data.limit=3     # smoke test
scripts/eval.sh configs/eval_baseline.yaml                        # full baseline

# override anything without editing the config:
scripts/eval.sh configs/eval_baseline.yaml --set "prompt_versions=[v2_native_cot_boxed]" generation.max_new_tokens.cot=2048

# MT training, then eval the checkpoint with the same eval config
scripts/train_mt.sh configs/train_mt_vi-zh.yaml
scripts/eval.sh configs/eval_baseline.yaml --set model.path=outputs/checkpoints/mt_vi-zh run_name=mt_vi-zh
```
