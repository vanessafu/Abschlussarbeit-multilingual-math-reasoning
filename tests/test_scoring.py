import pytest

from mmr.prompts import PROMPT_VERSIONS
from mmr.scoring import exact_match, extract_answer, last_boxed

V = PROMPT_VERSIONS


@pytest.mark.parametrize("text, expected", [
    ("so \\boxed{1003}.", "1003"),
    ("\\boxed{1} then \\boxed{\\frac{9}{32}\\sqrt{2}}", "\\frac{9}{32}\\sqrt{2}"),
    ("\\boxed{\\frac{1", None),
    ("no box", None),
])
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


def test_extract_per_version():
    assert extract_answer(" 1003\nmore", V["v1_native_direct"], "de") == "1003"
    assert extract_answer(" $3n$.", V["v4_en_direct"], "vi") == "3n"
    assert extract_answer("... daher \\boxed{2016}.", V["v2_native_cot_boxed"], "de") == "2016"
    assert extract_answer(" 2016", V["v3_native_direct_boxed"], "de") is None  # format failure
    assert extract_answer("... Final answer: $n^2-n+1$.", V["v5_en_cot"], "uk") == "n^2-n+1"
    assert extract_answer("... 最终答案：6", V["v5_en_cot"], "zh") is None  # v5 expects English marker
    assert extract_answer("", V["v1_native_direct"], "en") is None


@pytest.mark.parametrize("pred, gold, ok", [
    ("1003", "1003", True),
    ("\\dfrac{9}{32}\\sqrt{2}", "\\frac{9}{32}\\sqrt{2}", True),
    ("(2n-1)!!", "(2n − 1)!!", True),
    ("(0,2),(0,-2)", "(0, 2), (0, -2)", True),
    ("\\left(1, 1\\right)", "(1, 1)", True),
    # LaTeX spellings the model may produce vs. the plain-text gold answers in m-imo
    ("\\{x, 5x, 7x, 11x\\}, \\{x, 11x, 19x, 29x\\}", "{x, 5x, 7x, 11x}, {x, 11x, 19x, 29x}", True),
    ("1, 2 \\pmod{4}", "1, 2 mod 4", True),
    ("1, 2 \\text{ mod } 4", "1, 2 mod 4", True),
    ("c \\ge 0, g(n) = n + c", "c \\geq 0, g(n) = n + c", True),
    ("c \\geq 0,\\; g(n)=n+c", "c \\geq 0, g(n) = n + c", True),
    ("2n^{2}-2n+1", "2n^2-2n+1", True),
    ("\\displaystyle\\left\\lfloor \\sqrt{n-1}\\right\\rfloor", "\\lfloor \\sqrt{n - 1} \\rfloor", True),
    ("x \\neq 0", "x \\ne 0", True),
    ("1004", "1003", False),
    ("2^{k}", "2^{k-n}", False),
    (None, "1003", False),
])
def test_exact_match(pred, gold, ok):
    assert exact_match(pred, gold) is ok
