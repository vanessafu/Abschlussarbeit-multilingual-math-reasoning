"""Collect summary.json files of several eval runs into one table.

    python -m mmr.results --runs_dir outputs/eval/baselines        # -> results.csv + results.md there
    python -m mmr.results --runs_dir ... --metrics acc_math_verify  # results.md with this metric only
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
    if sub.empty:  # e.g. MGSM-only runs (v7)
        return pd.DataFrame()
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


def _md(table: pd.DataFrame) -> str:
    return table.round(3).to_markdown(index=False) + "\n\n"


def best_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per test file x language (+ mean): the (model, prompt version) with the highest accuracy."""
    acc = accuracy_table(df, metric)
    rows = []
    for test_file, sub in acc.groupby(level="test_file", sort=True):
        for col in sub.columns:
            if sub[col].isna().all():
                continue
            model, _, version = sub[col].idxmax()
            rows.append({"test_file": test_file, "lang": col, "model": model,
                         "prompt_version": version, metric.removeprefix("acc_"): sub[col].max()})
    return pd.DataFrame(rows)


def write_per_test_file(f, df: pd.DataFrame, metrics: list[str]) -> None:
    """One section per test file. Per metric: one table per model (rows: prompt versions);
    then the no-answer rate and the best setting per language."""
    for test_file in sorted(df["test_file"].unique()):
        sub = df[df["test_file"] == test_file]
        f.write(f"## {test_file}\n\n")
        for metric in metrics:
            table = accuracy_table(sub, metric).droplevel("test_file").reset_index()
            f.write(f"### {metric.removeprefix('acc_')}\n\n")
            for model, t in table.groupby("model", sort=True):
                f.write(f"#### model: {model}\n\n" + _md(t.drop(columns="model")))
        no_ans = accuracy_table(sub, "no_answer_rate").droplevel("test_file").reset_index()
        f.write("### no-answer rate\n\n" + _md(no_ans))
        for metric in metrics:
            best = best_table(sub, metric).drop(columns="test_file")
            f.write(f"### best setting per language ({metric.removeprefix('acc_')})\n\n" + _md(best))


def write_best_overview(f, df: pd.DataFrame, metrics: list[str]) -> None:
    """Across test files: the best (model, prompt version) by mean accuracy over languages."""
    f.write("# Best setting per test file (by mean over languages)\n\n")
    for metric in metrics:
        best = best_table(df, metric)
        best = best[best["lang"] == "mean"].drop(columns="lang")
        f.write(f"## {metric.removeprefix('acc_')}\n\n" + _md(best))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="outputs/eval/baselines")
    p.add_argument("--metrics", nargs="+", help="acc_<metric> columns for results.md (default: all; the CSVs always have all)")
    args = p.parse_args()

    df = load_results(args.runs_dir)
    if df.empty:
        raise SystemExit(f"No summary.json found under {args.runs_dir}")
    out = Path(args.runs_dir)
    df.to_csv(out / "results_long.csv", index=False)

    # every acc_<metric> column present in the runs (older runs may lack math_verify -> NaN)
    metrics = [c for c in df.columns if c.startswith("acc_")]
    for metric in metrics:
        acc = accuracy_table(df, metric)
        acc.to_csv(out / f"results_{metric}.csv")
        print(f"\n== {metric} ==\n" + acc.round(3).to_string())
    mclm = mclm_combined(df)
    if args.metrics:
        metrics = [m for m in metrics if m in args.metrics]
    with open(out / "results.md", "w", encoding="utf-8") as f:
        f.write("# Results per test file\n\n")
        write_per_test_file(f, df, metrics)
        if not mclm.empty:
            mclm.to_csv(out / "results_mclm_long.csv", index=False)
            for metric in metrics:
                accuracy_table(mclm, metric).to_csv(out / f"results_mclm_{metric}.csv")
            f.write(f"# MCLM ({' + '.join(MCLM_PARTS)}, pooled: sum correct / sum n)\n\n")
            write_per_test_file(f, mclm, metrics)
        write_best_overview(f, pd.concat([df, mclm]), metrics)
    print(f"\nSaved results_long.csv, results_<metric>.csv, results_mclm_*.csv, results.md to {out}")


if __name__ == "__main__":
    main()
