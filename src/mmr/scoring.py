"""Answer extraction + correctness metrics.

extract_answer() turns a completion into an answer string (or None if no answer found).
Each metric in METRICS maps (pred, gold) -> bool; accuracy = mean over examples.
To add a metric (e.g. symbolic equivalence via `math-verify`), write a function and
register it in METRICS, then list it under `metrics:` in the config.
"""

import re

from mmr.prompts import PromptVersion, get_texts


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
        marker = get_texts(version, test_lang)["final"]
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
_SPACES = ["\\!", "\\,", "\;", "\\:", "\\quad", "\\qquad", "\\ ", "~", "$", " ", "\u00a0"]
_REGEX = [
    (re.compile(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^{}]*)\}"), r"\1"),  # \text{mod} -> mod
    (re.compile(r"\\pmod\{([^{}]*)\}"), r"mod\1"),                                      # \pmod{4} -> mod4
    (re.compile(r"\\(ge|le|ne)(?![a-zA-Z])"), r"\\\1q"),                                 # \ge -> \geq
    (re.compile(r"([\^_])\{([^{}])\}"), r"\1\2"),                                        # x^{2} -> x^2
]


def normalize(ans: str) -> str:
    for a, b in _REPLACE.items():
        ans = ans.replace(a, b)
    for pattern, repl in _REGEX:
        ans = pattern.sub(repl, ans)
    for sp in _SPACES:
        ans = ans.replace(sp, "")
    return ans.rstrip(".")


def exact_match(pred: str | None, gold: str) -> bool:
    return pred is not None and normalize(pred) == normalize(gold)


METRICS = {
    "em": exact_match,
    # "math_verify": ...,   # later: symbolic equivalence
}


def score(pred: str | None, gold: str, metrics: list[str]) -> dict[str, bool]:
    return {m: METRICS[m](pred, gold) for m in metrics}


def accuracy(records: list[dict], metrics: list[str]) -> dict:
    n = len(records)
    out = {f"acc_{m}": sum(r["correct"][m] for r in records) / n if n else 0.0 for m in metrics}
    out["no_answer_rate"] = sum(r["pred"] is None for r in records) / n if n else 0.0
    out["n"] = n
    return out
