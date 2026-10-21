"""Collect summary.json files of several eval runs into one table.

    python -m mmr.results --runs_dir outputs/eval/baselines        # -> results.csv + results.md there
    # in a notebook:  from mmr.results import load_results
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def load_results(runs_dir: str | Path) -> pd.DataFrame:
    """One row per (model, test file, prompt version, language)."""
    rows = []
    for summary_path in sorted(Path(runs_dir).glob("*/summary.json")):
        run_dir = summary_path.parent
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        summary = json.loads(summary_path.read_text())
        for version, per_lang in summary.items():
            for lang, m in per_lang.items():
                rows.append({
                    "run": run_dir.name,
                    "model": Path(cfg["model"]["path"]).name,
                    "test_file": Path(cfg["data"]["test_file"]).stem,
                    "prompt_version": version,
                    "lang": lang,
                    **m,
                })
    return pd.DataFrame(rows)


def accuracy_table(df: pd.DataFrame, metric: str = "acc_em") -> pd.DataFrame:
    """Rows: model x test file x prompt version; columns: languages + mean."""
    langs = list(dict.fromkeys(df["lang"]))  # keep config order
    table = df.pivot_table(index=["model", "test_file", "prompt_version"], columns="lang",
                           values=metric, aggfunc="first")[langs]
    table["mean"] = table.mean(axis=1)
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="outputs/eval/baselines")
    args = p.parse_args()

    df = load_results(args.runs_dir)
    if df.empty:
        raise SystemExit(f"No summary.json found under {args.runs_dir}")
    out = Path(args.runs_dir)
    df.to_csv(out / "results_long.csv", index=False)

    # every acc_<metric> column present in the runs (older runs may lack math_verify -> NaN)
    metrics = [c for c in df.columns if c.startswith("acc_")]
    no_ans = accuracy_table(df, "no_answer_rate")
    with open(out / "results.md", "w", encoding="utf-8") as f:
        for metric in metrics:
            acc = accuracy_table(df, metric)
            acc.to_csv(out / f"results_{metric}.csv")
            f.write(f"## Accuracy ({metric.removeprefix('acc_')})\n\n" + acc.round(3).to_markdown() + "\n\n")
            print(f"\n== {metric} ==\n" + acc.round(3).to_string())
        f.write("## No-answer rate (format failures)\n\n" + no_ans.round(3).to_markdown() + "\n")
    print(f"\nSaved results_long.csv, results_<metric>.csv, results.md to {out}")


if __name__ == "__main__":
    main()
