"""Statistics, text features and plots for notebooks/baseline_results.ipynb.

    from mmr.analysis import load_predictions, add_text_features, paired_effects

Unit of analysis is one problem: the same problem is answered under every prompt version and in every
language, so prompt comparisons are paired (McNemar / Wilcoxon signed-rank) and confidence intervals
come from a bootstrap over problems (stratified by dataset). The "mean" over languages is the
per-problem average over languages, so the 5 translations of one problem are never treated as
independent samples.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mmr.prompts import LABELS, PROMPT_VERSIONS, get_labels
from mmr.scoring import last_boxed

DIFFICULTY = {"benchmax-math": "easy", "mt-math100": "medium", "mt-aime2024": "hard", "m-imo": "hard"}
DIFF_ORDER = ["easy", "medium", "hard"]
LANG_ORDER = ["en", "de", "zh", "uk", "vi"]
SINGLE_FILE = {"benchmax-math"}  # datasets without v1/v2/v3 variants


# ---------------------------------------------------------------- loading
def load_predictions(runs_dir: str | Path, variant: str = "v3_math_latex") -> pd.DataFrame:
    """One row per (model, dataset, prompt version, language, problem), for one test-file variant
    per dataset (so no problem is counted twice). Prompt factors instr / cot / boxed as columns."""
    frames = []
    for summary in sorted(Path(runs_dir).glob("*/summary.json")):
        run_dir = summary.parent
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        dataset, _, var = Path(cfg["data"]["test_file"]).stem.partition(".")
        if dataset not in DIFFICULTY or (var != variant and dataset not in SINGLE_FILE):
            continue
        budget = cfg["generation"]["max_new_tokens"]
        for path in sorted(run_dir.glob("*/predictions_*.jsonl")):
            version = path.parent.name
            if version not in PROMPT_VERSIONS:
                continue
            v = PROMPT_VERSIONS[version]
            p = pd.read_json(path, lines=True, dtype=False)  # keep answers as strings
            p = p.join(pd.json_normalize(p.pop("correct")).astype(float))
            frames.append(p.assign(
                model=Path(cfg["model"]["path"]).name, dataset=dataset, difficulty=DIFFICULTY[dataset],
                prompt_version=version, lang=path.stem.removeprefix("predictions_"),
                instr=v.instruction_lang, cot=v.cot, boxed=v.answer_format == "boxed",
                budget=budget["cot" if v.cot else "direct"]))
    P = pd.concat(frames, ignore_index=True)
    P["uid"] = P["dataset"] + "/" + P["id"].astype(str)
    P["no_answer"] = P["pred"].isna().astype(float)
    P["difficulty"] = pd.Categorical(P["difficulty"], DIFF_ORDER, ordered=True)
    return P


# ---------------------------------------------------------------- paired tests
def _boot_means(d: np.ndarray, strata: np.ndarray, B: int, rng) -> np.ndarray:
    """Bootstrap distribution of mean(d), resampling problems within each stratum (dataset)."""
    total = np.zeros(B)
    for s in np.unique(strata):
        ds = d[strata == s]
        total += ds[rng.integers(0, len(ds), (B, len(ds)))].sum(1)
    return total / len(d)


def _mcnemar_p(d: np.ndarray, alternative: str) -> float:
    """Exact McNemar test on paired 0/1 outcomes (d = b - a in {-1, 0, 1})."""
    from scipy.stats import binomtest

    gain, loss = int((d > 0).sum()), int((d < 0).sum())
    if gain + loss == 0:
        return 1.0
    return binomtest(gain, gain + loss, 0.5, alternative=alternative).pvalue


def _wilcoxon_p(d: np.ndarray, alternative: str) -> float:
    """Wilcoxon signed-rank test on per-problem differences (problems without a difference dropped)."""
    from scipy.stats import wilcoxon

    if not np.any(d != 0):
        return 1.0
    return wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue


def paired_effects(P: pd.DataFrame, pairs: dict[str, tuple[str, str]], metric: str,
                   by: tuple[str, ...] = ("model",), langs: list[str] | None = None,
                   alternative: str = "greater", B: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Effect of switching prompt version a -> b on a 0/1 column, paired by problem.

    One row per (by..., pair, lang) plus lang="mean". Columns: acc_a, acc_b, delta = acc_b - acc_a,
    95% bootstrap CI, p (exact McNemar per language, Wilcoxon signed-rank on the per-problem mean; one-sided
    for alternative="greater" i.e. H1: b > a), p_holm (Holm over all rows of this call), and
    p_boot_pos = bootstrap share of resamples with delta > 0.
    """
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(seed)
    rows = []
    for key, g in P.groupby(list(by), observed=True):
        key = key if isinstance(key, tuple) else (key,)
        for label, (a, b) in pairs.items():
            sub = g[g["prompt_version"].isin([a, b])]
            if sub["prompt_version"].nunique() < 2:
                continue
            w = sub.pivot_table(index=["uid", "dataset"], columns=["lang", "prompt_version"],
                                values=metric, aggfunc="first").dropna()
            present = set(w.columns.get_level_values(0))
            use = [l for l in (langs or LANG_ORDER + sorted(present - set(LANG_ORDER))) if l in present]
            strata = w.index.get_level_values("dataset").to_numpy()
            diffs = {l: (w[(l, b)] - w[(l, a)]).to_numpy() for l in use}
            diffs["mean"] = np.mean([diffs[l] for l in use], axis=0)
            for l, d in diffs.items():
                acc_a = w[[(x, a) for x in use]].to_numpy().mean() if l == "mean" else w[(l, a)].mean()
                boot = _boot_means(d, strata, B, rng)
                p = (_wilcoxon_p(d, alternative) if l == "mean"
                     else _mcnemar_p(d, "greater" if alternative == "greater" else "two-sided"))
                rows.append({**dict(zip(by, key)), "pair": label, "a": a, "b": b, "lang": l, "n": len(d),
                             "acc_a": acc_a, "acc_b": acc_a + d.mean(), "delta": d.mean(),
                             "ci_lo": np.quantile(boot, 0.025), "ci_hi": np.quantile(boot, 0.975),
                             "p": p, "p_boot_pos": (boot > 0).mean()})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = multipletests(out["p"], method="holm")[1]
    return out


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def effect_table(eff: pd.DataFrame, index=("model", "pair"), pct: bool = True) -> pd.DataFrame:
    """Readable table: cells 'Δ [CI] stars' (percentage points, stars from Holm-adjusted p)."""
    f = 100 if pct else 1
    cell = eff.apply(lambda r: f"{r.delta * f:+.1f} [{r.ci_lo * f:+.1f}, {r.ci_hi * f:+.1f}]{stars(r.p_holm)}", axis=1)
    t = eff.assign(cell=cell).pivot_table(index=list(index), columns="lang", values="cell", aggfunc="first", sort=False)
    return t[[c for c in eff["lang"].unique() if c in t.columns]]


def wilson(k, n, z: float = 1.96):
    """Wilson score interval for a binomial proportion (arrays ok)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def rate_table(P: pd.DataFrame, col: str, by: list[str]) -> pd.DataFrame:
    """Share of rows with col == 1 per group, with Wilson 95% CI."""
    t = P.groupby(by, observed=True)[col].agg(k="sum", n="count").reset_index()
    t["rate"] = t["k"] / t["n"]
    t["lo"], t["hi"] = wilson(t["k"], t["n"])
    return t


def mh_odds_ratio(P: pd.DataFrame, exposure: str, outcome: str, strata: str = "uid") -> dict:
    """Mantel-Haenszel odds ratio of outcome for exposure, stratified by problem (controls for
    problem difficulty: only problems with both exposed and unexposed outputs contribute)."""
    from statsmodels.stats.contingency_tables import StratifiedTable

    tables = []
    for _, g in P.groupby(strata):
        t = pd.crosstab(g[exposure].astype(bool), g[outcome].astype(bool)).reindex(
            index=[True, False], columns=[True, False], fill_value=0).to_numpy()
        if t[0].sum() and t[1].sum() and t[:, 0].sum() and t[:, 1].sum():
            tables.append(t)
    if not tables:
        return {"or_mh": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "strata": 0}
    st = StratifiedTable(tables)
    lo, hi = st.oddsratio_pooled_confint()
    return {"or_mh": st.oddsratio_pooled, "ci_lo": lo, "ci_hi": hi, "p": st.test_null_odds().pvalue,
            "strata": len(tables)}


# ---------------------------------------------------------------- text features
# Self-reflection markers (all languages checked on every output: the model may switch language).
BACKTRACK = re.compile("|".join([
    r"\bwait\b", r"\bhmm+\b", r"\boops\b", r"\bon second thought", r"\b(?:that|this|it) (?:is|was|'s) (?:wrong|incorrect|not (?:right|correct))",
    r"\bmistake\b", r"\bmade an error", r"\blet me correct", r"\blet's correct", r"\breconsider", r"\bre-?evaluat",
    r"\bwarte\b", r"\bmoment mal", r"\bdas (?:ist|war) falsch", r"\bfehler\b", r"\bkorrigier",
    r"等等", r"等一下", r"不对", r"错了", r"有误", r"更正", r"纠正", r"重新考虑", r"重新计算",
    r"зачекай", r"стоп", r"помилк", r"неправильн", r"виправ",
    r"\bkhoan\b", r"đợi đã", r"sai rồi", r"nhầm", r"sửa lại", r"tính lại",
]), re.I)
VERIFY = re.compile("|".join([
    r"\b(?:let me|let's|we can|we) (?:double[- ]?)?(?:check|verify)", r"\brecheck", r"\bdouble[- ]check", r"\bverif(?:y|ication)\b",
    r"\büberprüf", r"\bprüfen\b", r"\bprobe\b",
    r"验证", r"检查", r"验算",
    r"перевір",
    r"kiểm tra", r"thử lại",
]), re.I)
FINAL_MARKERS = sorted({t["final"] for t in LABELS.values()}, key=len, reverse=True)

_MATH = re.compile(r"\$\$.*?\$\$|\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]|```.*?(?:```|$)|\\begin\{(\w+\*?)\}.*?\\end\{\1\}", re.S)
_CMD = re.compile(r"\\[a-zA-Z]+")
_TEXT = re.compile(r"\\(?:text|textbf|textit|mbox)\{([^{}]*)\}")  # prose inside math, e.g. align* solutions
_VI = set("ăâđêôơưàáảãạằắẳẵặầấẩẫậèẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")
_SW = {
    "en": {"the", "and", "is", "of", "to", "we", "that", "this", "with", "for", "are", "so", "be", "it", "in", "by",
           "then", "can", "number", "find", "which", "therefore", "since"},
    "de": {"der", "die", "das", "und", "ist", "wir", "nicht", "mit", "ein", "eine", "für", "von", "dass", "den", "dem",
           "zu", "auf", "sich", "also", "es", "sind", "wird", "durch", "daher", "somit"},
}


def segment_lang(text: str) -> str | None:
    """Language of a short natural-language segment (math/LaTeX already removed): en/de/zh/uk/ru/vi,
    or None if too short / undecidable. Script first, then Vietnamese diacritics, then stopwords."""
    letters = [c for c in text if c.isalpha()]
    n = len(letters)
    if n < 8:
        return None
    if sum("\u4e00" <= c <= "\u9fff" for c in letters) / n > 0.3:
        return "zh"
    if sum("\u0400" <= c <= "\u04ff" for c in letters) / n > 0.3:
        return "ru" if re.search(r"[ыэъё]", text, re.I) and not re.search(r"[іїєґ]", text, re.I) else "uk"
    low = text.lower()
    if sum(c in _VI for c in low) / n > 0.04:
        return "vi"
    words = re.findall(r"[^\W\d_]+", low)
    en, de = (sum(w in _SW[l] for w in words) for l in ("en", "de"))
    de += 2 * len(re.findall(r"[äöüß]", low))
    if en == de:
        return None
    return "en" if en > de else "de"


def text_langs(text: str) -> tuple[str | None, dict, int]:
    """(dominant language, {lang: share of letters}, number of language switches between segments)."""
    prose = _CMD.sub(" ", _MATH.sub(lambda m: "\n" + "\n".join(_TEXT.findall(m.group())) + "\n", text))
    segs = [s for s in re.split(r"\n+|(?<=[.!?。！？])\s+", prose) if s.strip()]
    counts, seq = {}, []
    for s in segs:
        l = segment_lang(s)
        if l:
            counts[l] = counts.get(l, 0) + sum(c.isalpha() for c in s)
            if not seq or seq[-1] != l:
                seq.append(l)
    total = sum(counts.values())
    if not total:
        return None, {}, 0
    shares = {l: c / total for l, c in counts.items()}
    return max(shares, key=shares.get), shares, len(seq) - 1


def latex_problems(text: str) -> list[str]:
    """Structural LaTeX errors in a completion (independent of whether the math is right)."""
    t = re.sub(r"\\[{}$]", "", text)  # escaped braces / dollars
    errs = []
    if t.count("{") != t.count("}"):
        errs.append("braces")
    # inline $ per line; a line with an odd count is only an error if no "$<digit>" could be currency ("$18 per day")
    odd_line = any(len(re.findall(r"(?<!\$)\$(?!\$)", line)) % 2 and not re.search(r"(?<!\$)\$\d", line)
                   for line in t.split("\n"))
    if odd_line or t.count("$$") % 2:
        errs.append("dollars")
    if t.count("\\(") != t.count("\\)") or t.count("\\[") != t.count("\\]"):
        errs.append("delimiters")
    if sorted(re.findall(r"\\begin\{(\w+\*?)\}", t)) != sorted(re.findall(r"\\end\{(\w+\*?)\}", t)):
        errs.append("environments")
    if "\\boxed{" in text and last_boxed(text) is None:
        errs.append("unclosed_boxed")
    return errs


def _answer_end(text: str) -> int | None:
    """Char offset where the first final answer ends (closed \\boxed{} or final-answer line)."""
    ends = []
    i = text.find("\\boxed{")
    if i != -1:
        depth, j = 0, i + len("\\boxed")
        for j in range(j, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                ends.append(j + 1)
                break
    for m in FINAL_MARKERS:
        k = text.find(m)
        if k != -1:
            nl = text.find("\n", k)
            ends.append(len(text) if nl == -1 else nl)
    return min(ends) if ends else None


def _rep_ngram(ids: list[int], n: int = 4) -> float:
    """Share of repeated n-grams: 1 - distinct/total (0 = no repetition, -> 1 = looping)."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def follows_format(completion: str, version: str, test_lang: str, n_tok: int) -> bool:
    """Did the output do what the prompt asked? boxed -> closed \\boxed{}; CoT plain -> final-answer
    marker the prompt asked for; direct -> answer only (<= 2 non-empty lines, <= 64 tokens)."""
    v = PROMPT_VERSIONS[version]
    texts = get_labels(v, test_lang)
    ok = True
    if v.answer_format == "boxed":
        ok &= last_boxed(completion) is not None
    elif v.cot:
        ok &= texts["final"] in completion
    if not v.cot:
        ok &= sum(bool(l.strip()) for l in completion.split("\n")) <= 2 and n_tok <= 64
    return bool(ok)


def add_text_features(P: pd.DataFrame, tokenizer=None) -> pd.DataFrame:
    """Per-output features for section 5. tokenizer: any HF fast tokenizer (all baselines share the
    Qwen vocabulary); without one, token counts are approximated by characters / 3."""
    comp = P["completion"].fillna("").tolist()
    if tokenizer is not None:
        enc = tokenizer(comp, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
    else:
        ids = [list(range(max(1, len(c) // 3))) for c in comp]
        offsets = [[(i * 3, i * 3 + 3) for i in range(len(x))] for x in ids]
    feats = []
    for c, tok, off, version, lang in zip(comp, ids, offsets, P["prompt_version"], P["lang"]):
        n_tok = len(tok)
        end = _answer_end(c)
        eff = n_tok if end is None else sum(1 for s, _ in off if s < end)
        dom, shares, switches = text_langs(c)
        lines = [l.strip() for l in c.split("\n") if l.strip()]
        lerr = latex_problems(c)
        feats.append({
            "n_tok": n_tok, "eff_tok": eff, "post_answer_tok": n_tok - eff if end is not None else 0,
            "rep4": _rep_ngram(tok), "line_rep": 1 - len(set(lines)) / len(lines) if lines else 0.0,
            "backtrack": bool(BACKTRACK.search(c)), "verify": bool(VERIFY.search(c)),
            "code_block": "```" in c, "latex_err": bool(lerr), "latex_err_types": ",".join(lerr),
            "reason_lang": dom, "lang_shares": shares, "lang_switches": switches,
            "format_ok": follows_format(c, version, lang, n_tok),
        })
    F = pd.DataFrame(feats, index=P.index)
    out = P.join(F)
    out["truncated"] = out["n_tok"] >= out["budget"] - 2  # hit max_new_tokens (re-tokenization may differ by 1)
    out["main_lang_share"] = [s.get(l, 0.0) for s, l in zip(out["lang_shares"], out["lang"])]
    out["mixed_lang"] = [sorted(s.values())[-2] >= 0.15 if len(s) > 1 else False for s in out["lang_shares"]]
    pred_text = out["pred"].fillna("").map(lambda s: _CMD.sub("", s))
    out["verbose_pred"] = pred_text.str.contains(r"[^\W\d_]{3,}", regex=True)  # "720 ways", "Es gibt 30 ..."
    return out


# ---------------------------------------------------------------- plots
MODEL_ORDER = ["Qwen3-1.7B-Base", "Qwen2.5-7B", "Qwen2.5-Math-7B"]


def model_palette(models) -> dict:
    import seaborn as sns

    models = [m for m in MODEL_ORDER if m in set(models)] + sorted(set(models) - set(MODEL_ORDER))
    return dict(zip(models, sns.color_palette("colorblind", len(models))))


def forest(eff: pd.DataFrame, title: str, col: str = "pair", y: str = "lang", hue: str = "model",
           xlabel: str = "Δ accuracy (percentage points)", ax_width: float = 3.6):
    """Point estimate + 95% CI per (col facet, y row, hue); filled marker = Holm p < .05."""
    import matplotlib.pyplot as plt

    cols = list(dict.fromkeys(eff[col]))
    ys = list(dict.fromkeys(eff[y]))
    pal = model_palette(eff[hue]) if hue == "model" else None
    hues = list(pal) if pal else list(dict.fromkeys(eff[hue]))
    fig, axes = plt.subplots(1, len(cols), figsize=(ax_width * len(cols), 0.45 * len(ys) * max(1, len(hues) / 2) + 1.2),
                             sharey=True, sharex=True, squeeze=False)
    step = 0.7 / max(1, len(hues))
    for ax, c in zip(axes[0], cols):
        for k, h in enumerate(hues):
            e = eff[(eff[col] == c) & (eff[hue] == h)].set_index(y).reindex(ys)
            pos = np.arange(len(ys)) + (k - (len(hues) - 1) / 2) * step
            color = pal[h] if pal else f"C{k}"
            ax.errorbar(e["delta"] * 100, pos, xerr=[(e["delta"] - e["ci_lo"]).clip(lower=0) * 100,
                                                    (e["ci_hi"] - e["delta"]).clip(lower=0) * 100],
                        fmt="none", ecolor=color, elinewidth=1.4, capsize=2)
            sig = e["p_holm"] < 0.05
            ax.scatter(e["delta"][sig] * 100, pos[sig.to_numpy()], color=color, s=28, zorder=3, label=h)
            ax.scatter(e["delta"][~sig] * 100, pos[~sig.to_numpy()], facecolor="white", edgecolor=color, s=28, zorder=3)
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set_title(c, fontsize=10)
        ax.set_yticks(range(len(ys)), ys)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.3)
        if "mean" in ys:
            ax.axhline(ys.index("mean") - 0.5, color="0.6", lw=0.6, ls="--")
    axes[0][0].invert_yaxis()
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    fig.suptitle(title + "   (filled = Holm-adjusted p < .05)", fontsize=11)
    fig.tight_layout()
    return fig


def delta_heatmap(eff: pd.DataFrame, title: str, facet: str = "model", rows: str = "pair", cols: str = "lang",
                  vmax: float | None = None, wrap: int | None = None):
    """Diverging heatmap of Δ (pp) with stars from Holm-adjusted p; one panel per facet value,
    `wrap` panels per row (default: all in one row)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    facets = [m for m in MODEL_ORDER if m in set(eff[facet])] if facet == "model" else list(dict.fromkeys(eff[facet]))
    vmax = vmax or float(np.nanmax(np.abs(eff["delta"]))) * 100
    wrap = wrap or len(facets)
    nrows = -(-len(facets) // wrap)
    fig, axes = plt.subplots(nrows, wrap, figsize=(2.5 + 1.0 * eff[cols].nunique() * wrap,
                                                   (0.55 * eff[rows].nunique() + 0.9) * nrows + 0.5), squeeze=False)
    axes = axes.reshape(1, -1)
    for ax in axes[0][len(facets):]:
        ax.set_axis_off()
    for ax, f in zip(axes[0], facets):
        e = eff[eff[facet] == f]
        val = e.pivot_table(index=rows, columns=cols, values="delta", sort=False) * 100
        ann = e.assign(s=[f"{d * 100:+.1f}{stars(p)}" for d, p in zip(e["delta"], e["p_holm"])]
                       ).pivot_table(index=rows, columns=cols, values="s", aggfunc="first", sort=False)
        ann = ann.reindex(index=val.index, columns=val.columns)
        sns.heatmap(val, annot=ann, fmt="", cmap="RdBu", center=0, vmin=-vmax, vmax=vmax, ax=ax,
                    cbar=f == facets[-1], cbar_kws={"label": "Δ (pp)"}, linewidths=0.5, annot_kws={"fontsize": 8})
        ax.set_title(f, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def rate_heatmap(t: pd.DataFrame, title: str, rows: str, cols: str, facet: str = "model",
                 cmap: str = "Reds", vmax: float | None = None):
    """Heatmap of rate_table() output (percent), one panel per facet value."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    facets = [m for m in MODEL_ORDER if m in set(t[facet])] if facet == "model" else list(dict.fromkeys(t[facet]))
    vmax = vmax or float(t["rate"].max()) * 100
    fig, axes = plt.subplots(1, len(facets), figsize=(1.5 + 1.0 * t[cols].nunique() * len(facets),
                                                      0.5 * t[rows].nunique() + 1.4), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], facets):
        val = t[t[facet] == f].pivot_table(index=rows, columns=cols, values="rate", observed=True, sort=False) * 100
        if cols == "lang":
            val = val[[l for l in LANG_ORDER if l in val.columns] + [l for l in val.columns if l not in LANG_ORDER]]
        sns.heatmap(val, annot=True, fmt=".1f", cmap=cmap, vmin=0, vmax=vmax, ax=ax, linewidths=0.5,
                    cbar=ax is axes[0][-1], cbar_kws={"label": "%"}, annot_kws={"fontsize": 8})
        ax.set_title(f, fontsize=10)
        ax.set_xlabel("")
        if ax is not axes[0][0]:
            ax.set_ylabel("")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def rate_bars(t: pd.DataFrame, title: str, x: str, hue: str = "model", col: str | None = None, ylabel: str = "%"):
    """Grouped bars of rate_table() output with Wilson 95% CI error bars."""
    import matplotlib.pyplot as plt

    cols = list(dict.fromkeys(t[col])) if col else [None]
    xs = list(dict.fromkeys(t[x]))
    pal = model_palette(t[hue]) if hue == "model" else {h: f"C{i}" for i, h in enumerate(dict.fromkeys(t[hue]))}
    fig, axes = plt.subplots(1, len(cols), figsize=(max(6.0, 0.9 * len(xs)) * len(cols), 3.6), sharey=True, squeeze=False)
    w = 0.8 / len(pal)
    for ax, c in zip(axes[0], cols):
        sub = t if c is None else t[t[col] == c]
        for k, (h, color) in enumerate(pal.items()):
            e = sub[sub[hue] == h].set_index(x).reindex(xs)
            pos = np.arange(len(xs)) + (k - (len(pal) - 1) / 2) * w
            ax.bar(pos, e["rate"] * 100, w, color=color, label=h)
            ax.errorbar(pos, e["rate"] * 100, yerr=[(e["rate"] - e["lo"]).clip(lower=0) * 100, (e["hi"] - e["rate"]).clip(lower=0) * 100],
                        fmt="none", ecolor="0.25", elinewidth=0.9, capsize=2)
        ax.set_xticks(range(len(xs)), xs, rotation=30, ha="right")
        ax.set_title("" if c is None else str(c), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def logit_or(df: pd.DataFrame, formula: str, groups: str = "uid") -> pd.DataFrame:
    """Logistic regression with cluster-robust SE (clusters = problems); odds ratios + 95% CI."""
    import statsmodels.formula.api as smf

    res = smf.logit(formula, data=df).fit(disp=0, cov_type="cluster",
                                         cov_kwds={"groups": pd.factorize(df[groups])[0]})
    ci = np.exp(res.conf_int())
    out = pd.DataFrame({"OR": np.exp(res.params), "ci_lo": ci[0], "ci_hi": ci[1], "p": res.pvalues})
    return out.drop(index="Intercept")


def or_forest(t: pd.DataFrame, title: str, term: str = "term", hue: str = "model"):
    """Odds ratios (log scale) with 95% CI, one row per term, one colour per model."""
    import matplotlib.pyplot as plt

    terms = list(dict.fromkeys(t[term]))
    pal = model_palette(t[hue])
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(terms) + 1.2))
    step = 0.7 / len(pal)
    for k, (h, color) in enumerate(pal.items()):
        e = t[t[hue] == h].set_index(term).reindex(terms)
        pos = np.arange(len(terms)) + (k - (len(pal) - 1) / 2) * step
        ax.errorbar(e["OR"], pos, xerr=[(e["OR"] - e["ci_lo"]).clip(lower=0), (e["ci_hi"] - e["OR"]).clip(lower=0)], fmt="o", color=color,
                    ms=4, capsize=2, label=h)
    ax.axvline(1, color="0.3", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(range(len(terms)), terms)
    ax.invert_yaxis()
    ax.set_xlabel("odds ratio (log scale)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig
