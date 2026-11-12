"""Answer extraction + correctness metrics.

extract_answer() turns a completion into an answer string (or None if no answer found).
Each metric in METRICS maps (pred, gold) -> bool; accuracy = mean over examples.
To add a metric (e.g. symbolic equivalence via `math-verify`), write a function and
register it in METRICS, then list it under `metrics:` in the config.

Every metric also exists as "<metric>_robust" (e.g. math_verify_robust): correct if the strict metric is,
or if the answer matches after the fallbacks below, so robust >= strict and only output that is wrong (or
has no recoverable answer) scores 0. Fallbacks never use the gold answer to decide what to extract.
  1. extraction (extract_answer_robust): no \\boxed{} -> the final-answer line (any language's final
     label, or an answer label at the start of a line) -> the result of the last "=" in the last line.
     Only for completions that ended on their own: a truncated one (max_new_tokens hit, mostly
     repetition loops) is full of numbers, a fallback there would match by chance.
  2. number spelling (normalize_number): "70.000" / "16,00" in comma-decimal languages (de, uzn, ...),
     "3360 inches", "\\$18", "1200 + 720 = 1920" -> the plain number.
"""

import re

from mmr.prompts import LABELS, PromptVersion, get_labels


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


_FINAL_MARKERS = sorted({l["final"] for l in LABELS.values()}, key=len, reverse=True)
_ANSWER_MARKERS = sorted({l["answer"] for l in LABELS.values()}, key=len, reverse=True)
_NUM = re.compile(r"-?\d[\d.,]*\d|-?\d")
_WORD = re.compile(r"(?<!\\)\b[^\W\d_]{3,}")  # natural-language word (not a \command, not x / n)


def _line_answer(text: str) -> str | None:
    """Answer in a final-answer line: the text itself if it is math (LaTeX answers), else the
    result of its last "=" or its last number ("The total cost is $794." -> 794)."""
    text = text.strip().rstrip("。.").strip()
    if not text:
        return None
    if not _WORD.search(re.sub(r"\\[a-zA-Z]+", " ", text)):
        return text.strip("$").strip() or None
    if "=" in text:
        m = _NUM.search(text.rsplit("=", 1)[1])
        if m:
            return m.group().rstrip(".,")
    nums = _NUM.findall(text)
    return nums[-1].rstrip(".,") if nums else None


def extract_answer_robust(completion: str, version: PromptVersion, test_lang: str,
                          truncated: bool = False) -> tuple[str | None, str]:
    """(answer, source): source = "format" (what extract_answer finds), "final_line", "last_result"
    or "none". Fallbacks only for completions that were not truncated."""
    ans = extract_answer(completion, version, test_lang)
    if ans is not None:
        return ans, "format"
    if truncated:
        return None, "none"
    lines = [l.strip() for l in completion.split("\n") if l.strip()]
    for line in reversed(lines):
        for marker in _FINAL_MARKERS:
            if marker in line:
                ans = _line_answer(line[line.rfind(marker) + len(marker):])
                if ans is not None:
                    return ans, "final_line"
        for marker in _ANSWER_MARKERS:
            if line.startswith(marker):
                ans = _line_answer(line[len(marker):])
                if ans is not None:
                    return ans, "final_line"
    if lines and "=" in lines[-1]:
        m = _NUM.search(lines[-1].rsplit("=", 1)[1])
        if m:
            return m.group().rstrip(".,"), "last_result"
    return None, "none"


# Languages that write "70.000" for 70000 and "16,00" for 16. A comma group of 3 digits ("1,500")
# stays a thousands separator (strip_thousands) everywhere: models often write English style there.
_COMMA_DECIMAL = {"de", "uzn", "uk", "vi", "hsb", "dsb"}
_UNIT_LEFT = re.compile(r"^[\s$€%°:;'’,.\-–a-zA-Z\u00C0-\u024F\u0400-\u04FF]*$")  # words, currency, °


def normalize_number(ans: str | None, lang: str) -> str | None:
    """A single number however it is spelled -> plain number; anything else unchanged."""
    if ans is None:
        return None
    s = re.sub(r"\\text\{([^{}]*)\}", r" \1 ", ans).replace("\\$", "$").replace("\\%", "%").strip()
    if "=" in s and re.fullmatch(r"[\d\s.,+\-*/×÷x()$€]+", s.rsplit("=", 1)[0]):
        s = s.rsplit("=", 1)[1]  # "1200 + 720 = 1920" -> "1920"
    nums = _NUM.findall(s)
    if len(nums) != 1:
        return ans
    rest = s.replace(nums[0], " ", 1)
    if not _UNIT_LEFT.fullmatch(rest) or re.search(r"(?<![^\W\d_])[a-zA-Z](?![^\W\d_])", rest):
        return ans  # "x^2", "2n", "3\sqrt{2}": not a number with a unit
    n = nums[0].rstrip(".,")
    if lang in _COMMA_DECIMAL:
        if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", n):
            n = n.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"-?\d+,\d{1,2}", n):
            n = n.replace(",", ".")
    return n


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


def score(pred: str | None, gold: str, metrics: list[str], robust_pred: str | None = None,
          lang: str = "en") -> dict[str, bool]:
    """metrics: names in METRICS, or "<name>_robust" (strict or match of robust_pred, as is or as a
    normalized number)."""
    out = {}
    for m in metrics:
        base = m.removesuffix("_robust")
        strict = METRICS[base](pred, gold)
        if m == base:
            out[m] = strict
        else:
            cands = {pred, robust_pred, normalize_number(pred, lang), normalize_number(robust_pred, lang)}
            out[m] = strict or any(METRICS[base](c, gold) for c in cands if c is not None and c != pred)
    return out


def accuracy(records: list[dict], metrics: list[str]) -> dict:
    n = len(records)
    out = {f"acc_{m}": sum(r["correct"][m] for r in records) / n if n else 0.0 for m in metrics}
    out["no_answer_rate"] = sum(r["pred"] is None for r in records) / n if n else 0.0
    if records and "pred_robust" in records[0]:
        out["no_answer_rate_robust"] = sum(r["pred_robust"] is None for r in records) / n
    if records and "truncated" in records[0]:
        out["truncated_rate"] = sum(bool(r["truncated"]) for r in records) / n
    out["n"] = n
    return out


# ---------------------------------------------------------------- gpt-oss harmony output
# Generated with skip_special_tokens=False: "<|channel|>analysis<|message|>...<|end|><|start|>assistant
# <|channel|>final<|message|>...<|return|>"
_FINAL_CH = "<|channel|>final<|message|>"
_HARMONY_TOKENS = re.compile(r"<\|(start|end|return|call|message|channel|constrain|endoftext)\|>")


def split_reasoning(completion: str, think: bool = False) -> tuple[str, str | None]:
    """(reasoning, final) for reasoning models. Qwen3 thinking mode (think=True): reasoning = up to the first
    </think>, final = after it, None if the model never closed the think block (cut off while thinking; the
    opening <think> may be in the prompt, as for Qwen3-*-Thinking-2507). Otherwise gpt-oss harmony
    (split_harmony)."""
    if think:
        head, sep, final = completion.partition("</think>")
        return head.replace("<think>", "").strip(), (final.strip() if sep else None)
    return split_harmony(completion)


def split_harmony(completion: str) -> tuple[str, str | None]:
    """(reasoning, final): final = the text of the last final-channel message, None if the model wrote none
    (e.g. cut off while reasoning). A completion without harmony markers is (completion, completion)."""
    if "<|channel|>" not in completion:
        return completion, completion
    head, sep, final = completion.rpartition(_FINAL_CH)
    head = (head if sep else completion).replace("<|start|>assistant", "").replace("<|channel|>analysis", "")
    reasoning = _HARMONY_TOKENS.sub("\n", head)
    if not sep:
        return reasoning.strip(), None
    return reasoning.strip(), _HARMONY_TOKENS.sub("", final).strip()
