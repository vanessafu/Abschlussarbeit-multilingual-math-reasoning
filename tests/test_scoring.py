import json
from pathlib import Path

import pytest

from mmr.prompts import PROMPT_VERSIONS
from mmr.scoring import exact_match, extract_answer, last_boxed, math_verify_match

V = PROMPT_VERSIONS

# Gold answers are read from the test files, so the tests break when the data changes.
DATA_DIR = Path(__file__).parent.parent / "data/test/m-imo"
TEST_FILES = ["m-imo.v2_full_latex.jsonl", "m-imo.v3_math_latex.jsonl"]
GOLD = {r["id"]: r["answer"] for r in map(json.loads, open(DATA_DIR / TEST_FILES[0], encoding="utf-8"))}


@pytest.mark.parametrize("text, expected", [
    ("so \\boxed{1003}.", "1003"),
    ("\\boxed{1} then \\boxed{\\frac{9\\sqrt{2}}{32}}", "\\frac{9\\sqrt{2}}{32}"),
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


def test_gold_identical_across_test_files():
    for name in TEST_FILES[1:]:
        other = {r["id"]: r["answer"] for r in map(json.loads, open(DATA_DIR / name, encoding="utf-8"))}
        assert other == GOLD, name


@pytest.mark.parametrize("metric", [exact_match, math_verify_match])
@pytest.mark.parametrize("pid", sorted(GOLD))
def test_gold_matches_itself(metric, pid):
    assert metric(GOLD[pid], GOLD[pid])


# (pred, problem id, em, math_verify): model spellings vs. the real gold answers
CASES = [
    ("1003", "m-imo-0", True, True),
    ("n = 1003", "m-imo-0", False, True),
    ("1004", "m-imo-0", False, False),
    (None, "m-imo-0", False, False),
    ("\\dfrac{9\\sqrt{2}}{32}", "m-imo-1", True, True),
    ("\\frac{9}{32}\\sqrt{2}", "m-imo-1", False, True),
    ("M = \\frac{9\\sqrt{2}}{32}", "m-imo-1", False, True),
    ("1", "m-imo-1", False, False),
    ("(0,2),(0,-2),(4,23),(4,-23)", "m-imo-2", True, True),
    ("(4, 23), (4, -23), (0, 2), (0, -2)", "m-imo-2", False, True),
    ("\\{(0,2),(0,-2),(4,23),(4,-23)\\}", "m-imo-2", False, True),
    ("(x,y)=(0,2),(0,-2),(4,23),(4,-23)", "m-imo-2", False, True),
    ("(0,2),(0,-2)", "m-imo-2", False, False),
    ("f(x)=\\frac{1}{x}, f(x)=x", "m-imo-4", False, True),
    ("f(x) = x", "m-imo-4", False, False),
    ("2^{k}", "m-imo-5", False, False),
    ("90^\\circ, 60^\\circ", "m-imo-6", False, True),
    ("60, 90", "m-imo-6", False, True),
    ("60^\\circ", "m-imo-6", False, False),
    ("g(n) = n + c,\\; c \\in \\mathbb{Z}_{\\geq 0}", "m-imo-8", True, True),
    ("g(n)=n+c, c\\geq 0", "m-imo-8", False, True),
    ("g(n)=n+1", "m-imo-8", False, False),
    ("\\{x, 11x, 19x, 29x\\}, \\{x, 5x, 7x, 11x\\}", "m-imo-9", False, True),
    ("\\{x, 5x, 7x, 11x\\}", "m-imo-9", False, False),
    ("(2n - 1)!!", "m-imo-10", True, True),
    ("n \\equiv 1, 2 \\pmod 4", "m-imo-11", False, True),
    ("1, 2 \\pmod{4}", "m-imo-11", False, True),
    ("n \\equiv 0 \\pmod{4}", "m-imo-11", False, False),
    ("\\displaystyle\\left\\lfloor \\sqrt{n-1}\\right\\rfloor", "m-imo-13", True, True),
    ("(2,2,2),(2,2,3),(2,6,11),(3,5,7)", "m-imo-14", False, True),
    ("(2,2,2),(2,2,3)", "m-imo-14", False, False),
    ("2n^{2}-2n+1", "m-imo-25", True, True),
    ("\\left(1, 1\\right)", "m-imo-26", True, True),
    ("(1, 2)", "m-imo-26", False, False),
]


@pytest.mark.parametrize("pred, pid, em, mv", CASES)
def test_metrics(pred, pid, em, mv):
    assert exact_match(pred, GOLD[pid]) is em
    assert math_verify_match(pred, GOLD[pid]) is mv
