"""Answer extraction + correctness metrics.

extract_answer() turns a completion into an answer string (or None if no answer found).
Each metric in METRICS maps (pred, gold) -> bool; accuracy = mean over examples.
To add a metric (e.g. symbolic equivalence via `math-verify`), write a function and
register it in METRICS, then list it under `metrics:` in the config.
"""

import re

from mmr.prompts import PromptVersion, get_labels


# ---------------------------------------------------------------- extraction
def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, handling nested braces like \\boxed{\\frac{1}{2}}."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None  # unclosed (e.g. generation cut off)


def extract_answer(completion: str, version: PromptVersion, test_lang: str) -> str | None:
    """Extraction follows the format the prompt asked for; returns None on format failure."""
    if version.answer_format == "boxed":
        ans = last_boxed(completion)
    elif version.cot:
        marker = get_labels(version, test_lang)["final"]
        idx = completion.rfind(marker)
        ans = completion[idx + len(marker):].strip().split("\n")[0] if idx != -1 else None
    else:  # direct plain answer: first non-empty line
        lines = [l for l in completion.strip().split("\n") if l.strip()]
        ans = lines[0] if lines else None
    if ans is None:
        return None
    ans = ans.strip().rstrip("。.").strip().strip("$").strip()
    return ans or None


# ---------------------------------------------------------------- metrics
# Purely textual normalization so that equivalent LaTeX spellings of the same answer match.
# Applied to both prediction and gold. No math reasoning (that belongs in a separate metric).
_REPLACE = {
    "\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\{": "{", "\\}": "}",
    "−": "-", "–": "-", "，": ",", "≥": "\\geq", "≤": "\\leq", "≠": "\\neq",
    "\\displaystyle": "", "\\left": "", "\\right": "", "\\bmod": "mod", "\\mod": "mod",
}
_SPACES = ["\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad", "\\ ", "~", "$", " ", "\u00a0"]
_REGEX = [
    (re.compile(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^{}]*)\}"), r"\1"),  # \text{mod} -> mod
    (re.compile(r"\\pmod\{([^{}]*)\}"), r"mod\1"),                                      # \pmod{4} -> mod4
    (re.compile(r"\\(ge|le|ne)(?![a-zA-Z])"), r"\\\1q"),                                 # \ge -> \geq
    (re.compile(r"([\^_])\{([^{}])\}"), r"\1\2"),                                        # x^{2} -> x^2
]


# An answer that is one number with thousands separators ("70,000", "\$70{,}000", "70\,000") ->
# "70000". Only the whole answer, so tuples like "(1,100)" stay intact. "." is not treated as a
# separator (de/vi "70.000"): it is ambiguous with decimals.
_THOUSANDS = re.compile(r"(\\\$)?\s*(\d{1,3}(?:(?:,|\{,\}|\\,|\\ |\s)\d{3})+)")


def strip_thousands(ans: str) -> str:
    m = _THOUSANDS.fullmatch(ans.strip())
    return (m[1] or "") + re.sub(r"\D", "", m[2]) if m else ans


def normalize(ans: str) -> str:
    ans = strip_thousands(ans)
    for a, b in _REPLACE.items():
        ans = ans.replace(a, b)
    for pattern, repl in _REGEX:
        ans = pattern.sub(repl, ans)
    for sp in _SPACES:
        ans = ans.replace(sp, "")
    return ans.rstrip(".")


def exact_match(pred: str | None, gold: str) -> bool:
    return pred is not None and normalize(pred) == normalize(gold)


# Symbolic equivalence via HF math-verify: order of set/tuple elements, "x =" prefixes, equivalent
# fractions, degree signs. units=False: the default unit stripping eats a trailing variable
# ("n + c" -> "n +"); degrees are handled without it.
_MV_CONFIG = None

# Side conditions on a free parameter are dropped (from gold and pred), so "g(n)=n+c" matches
# "g(n) = n + c,\ c \in \mathbb{Z}_{\ge 0}": "c \in \mathbb{..}", "(x \in \mathbb{..})", "c \geq 0".
_MV_CONDITION = re.compile(
    r"^\(?\s*[a-zA-Z]\s*(?:\\in\s*\\mathbb\{?[A-Z]\}?.*|(?:\\geq?|\\geqslant|>|≥)\s*0)\s*\)?$")
_MV_DROP = re.compile(r"\\text\{\s*(?:and permutations|und Permutationen)\s*\}|\\[ ,;!]|\\q?quad")


def _split_top_level(ans: str) -> list[str]:
    """Split at commas that are not inside (), [], {}."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(ans):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(ans[start:i])
            start = i + 1
    parts.append(ans[start:])
    return parts


def _mv_clean(ans: str) -> str:
    ans = _MV_DROP.sub(" ", strip_thousands(ans))
    # "(x \in ...)" after the last answer part, without a separating comma
    ans = re.sub(r"\s*\(\s*[a-zA-Z]\s*\\in\s*\\mathbb[^()]*\)\s*$", "", ans)
    parts = [p.strip() for p in _split_top_level(ans)]
    kept = [p for p in parts if not _MV_CONDITION.match(p)]
    return ", ".join(kept or parts)


def math_verify_match(pred: str | None, gold: str) -> bool:
    global _MV_CONFIG
    if pred is None:
        return False
    from latex2sympy2_extended import NormalizationConfig
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    if _MV_CONFIG is None:
        _MV_CONFIG = [LatexExtractionConfig(normalization_config=NormalizationConfig(
            basic_latex=True, units=False, malformed_operators=False, nits=False, boxed="all",
            equations=False)), ExprExtractionConfig()]
    try:
        g = parse(f"${_mv_clean(gold)}$", extraction_config=_MV_CONFIG)
        p = parse(f"${_mv_clean(pred)}$", extraction_config=_MV_CONFIG)
        return bool(g and p and verify(g, p))  # order matters: verify(gold, pred)
    except Exception:
        return False


METRICS = {
    "em": exact_match,
    "math_verify": math_verify_match,
}


def score(pred: str | None, gold: str, metrics: list[str]) -> dict[str, bool]:
    return {m: METRICS[m](pred, gold) for m in metrics}


def accuracy(records: list[dict], metrics: list[str]) -> dict:
    n = len(records)
    out = {f"acc_{m}": sum(r["correct"][m] for r in records) / n if n else 0.0 for m in metrics}
    out["no_answer_rate"] = sum(r["pred"] is None for r in records) / n if n else 0.0
    out["n"] = n
    return out
