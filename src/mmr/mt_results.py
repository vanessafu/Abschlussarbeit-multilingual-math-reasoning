"""MT LoRA runs vs. the base model on MGSM: one results.md per MT model plus an overview.

    python -m mmr.mt_results --runs_dir outputs/eval/mt_lora --baseline_dir outputs/eval/baselines/v7

One dir per MT model (<exp> = basename of the training output_dir), holding its runs
runs_dir/<exp>/<base>-<exp>[-step<N>]__mgsm (scripts/run_mt_lora.sh, scripts/run_mt_ckpt_mgsm.sh); the run without
-step<N> is the checkpoint picked by dev chrF++ (<output_dir>/<merged>/selected_checkpoint.txt).
Step 0 = the base model, from baseline_dir.

    runs_dir/<exp>/results.md    per step: accuracy (+ dev chrF++), no-answer rate; best step vs base model
    runs_dir/<exp>/results_long.csv
    runs_dir/results.md          best step of every model vs base model (paired 95% CI); no-answer rate per language
    runs_dir/results_long.csv    all runs, one row per (model, step, prompt version, language)
--name results_robust --metric acc_math_verify_robust: the same tables as results_robust.md (the csv files are
metric-independent and shared).

Best step = highest accuracy averaged over all (prompt version, language) cells. It is picked on the MGSM test set
itself, so the overview is optimistic for every model alike; the dev-chrF++ checkpoint is marked "final" per model.
CI: paired over the same questions, d_i = correct_model - correct_base, mean(d) +- 1.96 * sd(d) / sqrt(n).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mmr.results import load_results

STEP_RE = re.compile(r"-step(\d+)__mgsm$")
KEYS = ["prompt_version", "lang"]


def _final_step(run_dir: Path) -> tuple[int, Path | None]:
    """Step of the dev-chrF++ checkpoint the final run was merged from, and the training output_dir."""
    merged = Path(yaml.safe_load((run_dir / "config.yaml").read_text())["model"]["path"])
    sel = (merged / "selected_checkpoint.txt").read_text()
    return int(re.search(r"checkpoint-(\d+)", sel).group(1)), merged.parent


def load_mt_runs(runs_dir: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    """results_long rows + exp / step / final / run_dir columns; exp -> training output_dir (for dev_chrf.json)."""
    exp_dirs = sorted({p.parent.parent for p in runs_dir.glob("*/*__mgsm/summary.json")})
    df = pd.concat([load_results(d).assign(exp=d.name) for d in exp_dirs], ignore_index=True)
    df = df[df["test_file"] == "mgsm"]
    steps, finals, ckpt_dirs = [], [], {}
    for exp, run in zip(df["exp"], df["run"]):
        m = STEP_RE.search(run)
        if m is None:
            step, ckpt_dirs[exp] = _final_step(runs_dir / exp / run)
        else:
            step = int(m[1])
        steps.append(step)
        finals.append(m is None)
    df = df.assign(step=steps, final=finals, run_dir=[str(runs_dir / e / r) for e, r in zip(df["exp"], df["run"])])
    # a step run duplicating the final checkpoint: keep the final run
    df = df.sort_values("final").drop_duplicates(["exp", "step", *KEYS], keep="last")
    return df, ckpt_dirs


def load_correct(run_dir: Path, version: str, lang: str, metric: str = "acc_math_verify") -> pd.Series:
    """Per-question correctness (metric without "acc_") of one run, indexed by question id."""
    rows = [json.loads(line) for line in open(run_dir / version / f"predictions_{lang}.jsonl")]
    key = metric.removeprefix("acc_")
    return pd.Series({r["id"]: bool(r["correct"][key]) for r in rows}, dtype=float)


def seed_dirs(run_dir: Path) -> dict[int, Path]:
    """Sampling seeds of one eval run: run_dir itself = seed 42 (the original run), plus every sibling
    <run_dir>__seed<s> (scripts/eval_polymath_thinking.sh SEED=s)."""
    out = {42: run_dir} if run_dir.exists() else {}
    for d in run_dir.parent.glob(f"{run_dir.name}__seed*"):
        m = re.search(r"__seed(\d+)$", d.name)
        if m:
            out[int(m[1])] = d
    return dict(sorted(out.items()))


def seed_cell(model_dir: Path, ref_dir: Path, version: str, lang: str, metric: str = "acc_math_verify",
              ref_version: str | None = None, only: list[int] | None = None) -> dict | None:
    """Multi-seed accuracy of (model, prompt version, language) and its paired difference to the reference run,
    over the seeds that BOTH have for this cell (same seeds = the same samples on both sides): per-problem
    correctness averaged over those seeds, then paired_delta over the problems. A seed counts once its
    predictions file exists (written in one go after generation). Returns {acc, n (seeds), seeds, delta, lo, hi}
    (delta / lo / hi None when model and reference are the same cell), or None if the cell has no run yet.
    only: restrict to these seeds (e.g. [42]: the reference row of the single-seed runs)."""
    ref_version = ref_version or version
    have = {s: d for s, d in seed_dirs(model_dir).items() if (d / version / f"predictions_{lang}.jsonl").exists()}
    ref = {s: d for s, d in seed_dirs(ref_dir).items() if (d / ref_version / f"predictions_{lang}.jsonl").exists()}
    seeds = sorted(set(have) & set(ref) & (set(only) if only else set(have)))
    if not seeds:
        return None
    m = pd.concat([load_correct(have[s], version, lang, metric) for s in seeds], axis=1).mean(axis=1)
    out = {"acc": float(m.mean()), "n": len(seeds), "seeds": seeds, "delta": None, "lo": None, "hi": None}
    if model_dir == ref_dir and version == ref_version:
        return out
    b = pd.concat([load_correct(ref[s], ref_version, lang, metric) for s in seeds], axis=1).mean(axis=1)
    out["delta"], out["lo"], out["hi"] = paired_delta(m, b)
    return out


def fmt_seed_cell(c: dict | None) -> str:
    """"acc (delta [95% CI])*" in pp, or "-"."""
    if c is None:
        return "-"
    if c["delta"] is None:
        return f"{c['acc']:.3f}"
    sig = "*" if c["lo"] > 0 or c["hi"] < 0 else ""
    return f"{c['acc']:.3f} ({100 * c['delta']:+.1f} [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}]){sig}"


def paired_delta(model: pd.Series, base: pd.Series) -> tuple[float, float, float]:
    """Accuracy difference model - base with a paired 95% CI."""
    d = (model - base.reindex(model.index)).dropna()
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return d.mean(), d.mean() - half, d.mean() + half


def _pp(x: float) -> str:
    return f"{100 * x:+.1f}"


def _md(table: pd.DataFrame, index: bool = True) -> str:
    return table.round(3).to_markdown(index=index) + "\n\n"


def step_table(df: pd.DataFrame, value: str, langs: list[str]) -> pd.DataFrame:
    """Rows: step (0 = base model), columns: languages (+ mean for accuracy)."""
    t = df.pivot_table(index="step", columns="lang", values=value, aggfunc="first")
    t = t[[l for l in langs if l in t.columns]]
    if value.startswith("acc_"):
        t["mean"] = t.mean(axis=1)
    return t


def best_step(df: pd.DataFrame, metric: str) -> int:
    trained = df[df["step"] > 0]
    return int(trained.groupby("step")[metric].mean().idxmax())


def delta_rows(exp_df: pd.DataFrame, base_df: pd.DataFrame, step: int, versions: list[str], langs: list[str],
               metric: str) -> list[dict]:
    """One row per (prompt version, language): base acc, model acc, delta with paired 95% CI."""
    rows = []
    for version in versions:
        for lang in langs:
            run = exp_df[(exp_df["step"] == step) & (exp_df["prompt_version"] == version) & (exp_df["lang"] == lang)]
            base = base_df[(base_df["prompt_version"] == version) & (base_df["lang"] == lang)]
            if run.empty or base.empty:
                continue
            model_c = load_correct(Path(run["run_dir"].iloc[0]), version, lang, metric)
            base_c = load_correct(Path(base["run_dir"].iloc[0]), version, lang, metric)
            delta, lo, hi = paired_delta(model_c, base_c)
            rows.append({"prompt_version": version, "lang": lang, "base": base[metric].iloc[0],
                         "model": run[metric].iloc[0], "delta_pp": 100 * delta, "ci_lo_pp": 100 * lo,
                         "ci_hi_pp": 100 * hi, "sig": "*" if lo > 0 or hi < 0 else ""})
    return rows


def delta_wide(rows: pd.DataFrame, langs: list[str]) -> pd.DataFrame:
    """Cells 'acc (delta [lo, hi])*', rows: prompt version, columns: languages."""
    cell = rows.apply(lambda r: f"{r.model:.3f} ({r.delta_pp:+.1f} [{r.ci_lo_pp:+.1f}, {r.ci_hi_pp:+.1f}]){r.sig}",
                      axis=1)
    t = rows.assign(cell=cell).pivot(index="prompt_version", columns="lang", values="cell")
    t = t.reindex(list(dict.fromkeys(rows["prompt_version"])))  # config order, not alphabetical
    return t[[l for l in langs if l in t.columns]].fillna("")


def write_model(out: Path, exp: str, exp_df: pd.DataFrame, base_df: pd.DataFrame, ckpt_dir: Path | None,
                versions: list[str], langs: list[str], metric: str, name: str = "results") -> None:
    dev = {}
    if ckpt_dir is not None and (ckpt_dir / "dev_chrf.json").exists():
        dev = {int(k): v["mean"] for k, v in json.loads((ckpt_dir / "dev_chrf.json").read_text()).items()
               if k != "best"}
    final = int(exp_df.loc[exp_df["final"], "step"].iloc[0]) if exp_df["final"].any() else None
    both = pd.concat([base_df.assign(step=0), exp_df])
    best = best_step(exp_df, metric)

    out.mkdir(parents=True, exist_ok=True)
    exp_df.drop(columns=["exp", "run_dir"]).sort_values(["step", *KEYS]).to_csv(out / "results_long.csv", index=False)
    with open(out / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(f"# {exp} ({metric.removeprefix('acc_')})\n\nStep 0 = base model (v7 baseline). Final (dev chrF++) checkpoint: step {final}. "
                f"Best MGSM step (mean over all prompt x language cells): step {best}.\n\n")
        f.write(f"## Best step {best} vs base model\n\nacc (delta in pp [paired 95% CI]), * = CI excludes 0\n\n")
        rows = pd.DataFrame(delta_rows(exp_df, base_df, best, versions, langs, metric))
        f.write(_md(delta_wide(rows, langs)))
        for title, value in [(metric.removeprefix("acc_"), metric), ("no-answer rate", "no_answer_rate")]:
            f.write(f"## {title} per step\n\n")
            for version in versions:
                t = step_table(both[both["prompt_version"] == version], value, langs)
                if value == metric and dev:
                    t["dev chrF++"] = [dev.get(s, np.nan) for s in t.index]
                t.index = [f"{s} (final)" if s == final else str(s) for s in t.index]
                f.write(f"### {version}\n\n" + _md(t.rename_axis("step")))


def write_overview(out: Path, df: pd.DataFrame, base_df: pd.DataFrame, versions: list[str], langs: list[str],
                   metric: str, name: str = "results") -> None:
    exps = sorted(df["exp"].unique())
    best = {exp: best_step(df[df["exp"] == exp], metric) for exp in exps}
    rows = pd.DataFrame([{"exp": exp, "step": best[exp], **r} for exp in exps
                         for r in delta_rows(df[df["exp"] == exp], base_df, best[exp], versions, langs, metric)])
    rows.to_csv(out / "results_best_vs_base.csv", index=False)
    with open(out / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(f"# MT LoRA vs base model (v7 baseline) on MGSM ({metric.removeprefix('acc_')})\n\n"
                "Per model: per-step tables in <model>/results.md.\n\n")
        f.write(f"## Best step per model vs base model ({metric.removeprefix('acc_')})\n\n"
                "Best step = highest mean accuracy over all prompt x language cells (picked on MGSM itself). "
                "Cells: acc (delta in pp [paired 95% CI]), * = CI excludes 0.\n\n")
        for version in versions:
            sub = rows[rows["prompt_version"] == version]
            base_row = sub.drop_duplicates("lang").set_index("lang")["base"].map("{:.3f}".format)
            t = pd.DataFrame({"base model": base_row}).T
            for exp in exps:
                e = sub[sub["exp"] == exp]
                t.loc[f"{exp} (step {best[exp]})"] = delta_wide(e, langs).iloc[0]
            f.write(f"### {version}\n\n" + _md(t[[l for l in langs if l in t.columns]].rename_axis("model")))

        f.write("## No-answer rate per language\n\nRows: models; columns: steps (0 = base model); "
                "empty = step not evaluated. f = final (dev chrF++) checkpoint.\n\n")
        both = pd.concat([df] + [base_df.assign(step=0, exp=exp, final=False) for exp in exps])
        for version in versions:
            for lang in langs:
                sub = both[(both["prompt_version"] == version) & (both["lang"] == lang)]
                if sub.empty:
                    continue
                t = sub.pivot_table(index="exp", columns="step", values="no_answer_rate", aggfunc="first")
                t = t.round(3).astype(object).where(t.notna(), "")
                for exp, step in sub.loc[sub["final"], ["exp", "step"]].itertuples(index=False):
                    t.loc[exp, step] = f"{t.loc[exp, step]} f"
                f.write(f"### {lang}, {version}\n\n" + t.rename_axis(index="model", columns="step").to_markdown()
                        + "\n\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="outputs/eval/mt_lora")
    p.add_argument("--baseline_dir", default="outputs/eval/baselines/v7")
    p.add_argument("--metric", default="acc_math_verify")
    p.add_argument("--name", default="results", help="basename of the .md tables")
    args = p.parse_args()
    runs_dir, base_dir = Path(args.runs_dir), Path(args.baseline_dir)

    base_all = load_results(base_dir)
    base_all = base_all[base_all["test_file"] == "mgsm"]
    base_all = base_all.assign(run_dir=[str(base_dir / r) for r in base_all["run"]])
    df, ckpt_dirs = load_mt_runs(runs_dir)
    # base model = the baseline whose name prefixes the MT runs (Qwen3-1.7B-Base-mt_v1_all -> Qwen3-1.7B-Base)
    first_run = df["run"].iloc[0]
    base_name = max((m for m in base_all["model"].unique() if first_run.startswith(m + "-")), key=len)
    versions = list(dict.fromkeys(df["prompt_version"]))
    # languages in config order (en, de, sw, ha, uzn), not the order the runs happened to be read in
    cfg_langs = yaml.safe_load((Path(df["run_dir"].iloc[0]) / "config.yaml").read_text())["languages"]
    langs = [l for l in cfg_langs if l in set(df["lang"])] + sorted(set(df["lang"]) - set(cfg_langs))
    base_df = base_all[(base_all["model"] == base_name) & base_all["prompt_version"].isin(versions)]

    df.drop(columns="run_dir").sort_values(["exp", "step", *KEYS]).to_csv(runs_dir / "results_long.csv", index=False)
    for exp, exp_df in df.groupby("exp"):
        write_model(runs_dir / exp, exp, exp_df, base_df, ckpt_dirs.get(exp), versions, langs, args.metric, args.name)
    write_overview(runs_dir, df, base_df, versions, langs, args.metric, args.name)
    print(f"Saved {args.name}.md, results_long.csv, results_best_vs_base.csv to {runs_dir}, "
          f"<model>/results.md for {', '.join(sorted(df['exp'].unique()))}")


if __name__ == "__main__":
    main()
