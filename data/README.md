# Data layout (files not tracked in git)

```
data/
  test/m-imo.jsonl          # made by scripts/prepare_mclm.py, safe to hand-edit
  train/mt/{src}-{tgt}.jsonl
```

Test file: one problem per line, one column per language + one shared answer:
```json
{"id": "m-imo-0", "en": "...", "de": "...", "zh": "...", "uk": "...", "vi": "...", "answer": "1003"}
```
`answer` is a LaTeX string (e.g. `\frac{9}{32}\sqrt{2}`). Note that it is escaped in JSON as `\\frac`.

MT file: `{"src": "...", "tgt": "..."}`
