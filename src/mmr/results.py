"""Collect summary.json files of several eval runs into one table.

    python -m mmr.results --runs_dir outputs/eval/baselines        # -> results.csv + results.md there
    # results.md also has the MCLM score: m-imo + mt-aime2024 + mt-math100 pooled per variant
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


# MCLM test set = these three pooled; test files are named <dataset>.<variant>.jsonl
MCLM_PARTS = ["m-imo", "mt-aime2024", "mt-math100"]


def mclm_combined(df: pd.DataFrame) -> pd.DataFrame:
    """Pool the MCLM parts per (model, variant, prompt version, lang): sum of correct / sum of n.
    Only where all parts have results, so a missing run can't silently shift the score."""
    parts = df["test_file"].str.split(".", n=1)
    sub = df.assign(dataset=parts.str[0], variant=parts.str[1])
    sub = sub[sub["dataset"].isin(MCLM_PARTS) & sub["variant"].notna()]
    rates = [c for c in df.columns if c.startswith("acc_")] + ["no_answer_rate"]
    keys = ["model", "variant", "prompt_version", "lang"]
    sub[rates] = sub[rates].mul(sub["n"], axis=0)  # rates -> counts
    g = sub.groupby(keys)
    out = g[rates + ["n"]].agg(lambda x: x.sum(skipna=False))  # NaN (metric missing in a part) stays NaN
    out = out[g["dataset"].nunique() == len(MCLM_PARTS)]
    out[rates] = out[rates].div(out["n"], axis=0)
    out = out.reset_index()
    out["test_file"] = "mclm." + out.pop("variant")
    return out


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
    mclm = mclm_combined(df)
    with open(out / "results.md", "w", encoding="utf-8") as f:
        for metric in metrics:
            acc = accuracy_table(df, metric)
            acc.to_csv(out / f"results_{metric}.csv")
            f.write(f"## Accuracy ({metric.removeprefix('acc_')})\n\n" + acc.round(3).to_markdown() + "\n\n")
            print(f"\n== {metric} ==\n" + acc.round(3).to_string())
        f.write("## No-answer rate (format failures)\n\n" + no_ans.round(3).to_markdown() + "\n")
        if not mclm.empty:
            mclm.to_csv(out / "results_mclm_long.csv", index=False)
            f.write(f"\n# MCLM ({' + '.join(MCLM_PARTS)}, pooled: sum correct / sum n)\n\n")
            for metric in metrics:
                acc = accuracy_table(mclm, metric)
                acc.to_csv(out / f"results_mclm_{metric}.csv")
                f.write(f"## Accuracy ({metric.removeprefix('acc_')})\n\n" + acc.round(3).to_markdown() + "\n\n")
                print(f"\n== MCLM {metric} ==\n" + acc.round(3).to_string())
    print(f"\nSaved results_long.csv, results_<metric>.csv, results_mclm_*.csv, results.md to {out}")


if __name__ == "__main__":
    main()
