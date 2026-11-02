from mmr.prompts import PROMPT_VERSIONS, build_math_prompt, get_labels, languages, stop_strings
from mmr.prompts.utils import BASE_LANGUAGES

V = PROMPT_VERSIONS


def test_all_versions_all_languages_build():
    for v in V.values():
        for lang in languages(v):
            p = build_math_prompt("Q?", v, lang)
            assert "Q?" in p and "{lang}" not in p


def test_native_vs_english_instruction():
    assert build_math_prompt("Q?", V["v1-native_direct"], "de").startswith("Beantworte")
    p = build_math_prompt("Q?", V["v1-en_direct"], "vi")
    assert p.startswith("Answer the following Vietnamese math problem.")
    assert p.endswith("Question: Q?\nAnswer:")
    assert "the following math problem" in build_math_prompt("Q?", V["v1-en_direct"], "en")


def test_format_instructions():
    assert "\\boxed{}" in build_math_prompt("Q?", V["v1-native_cot_boxed"], "zh")
    assert "\\boxed{}" in build_math_prompt("Q?", V["v1-native_direct_boxed"], "uk")
    assert "\\boxed" not in build_math_prompt("Q?", V["v1-native_direct"], "uk")
    assert '"Final answer:"' in build_math_prompt("Q?", V["v1-en_cot"], "uk")
    assert build_math_prompt("Q?", V["v1-native_cot_boxed"], "zh").endswith("问题：Q?\n解答：")


def test_boxed_versions_mention_latex():
    for lang in BASE_LANGUAGES:
        for v in ["v1-native_cot_boxed", "v1-native_direct_boxed"]:
            assert "LaTeX" in build_math_prompt("Q?", V[v], lang)
        assert "LaTeX" not in build_math_prompt("Q?", V["v1-native_direct"], lang)


def test_stops():
    assert "\n\n" in stop_strings(V["v1-native_direct"], "de")
    assert "\n\n" not in stop_strings(V["v1-native_cot_boxed"], "de")


def test_pivot_instruction():
    p = build_math_prompt("Q?", V["v1-zh_cot"], "vi")
    assert p.startswith("请逐步解答下面的越南语数学题。") and p.endswith("问题：Q?\n解答：")
    # with the problem in the instruction language, no language name: same as the native prompt
    assert build_math_prompt("Q?", V["v1-zh_direct"], "zh") == build_math_prompt("Q?", V["v1-native_direct"], "zh")
    assert build_math_prompt("Q?", V["v1-native_direct"], "zh").startswith("回答下面的数学题。")


def test_few_shot():
    for name, v in V.items():
        if v.prompt_set in ("v1", "v7"):
            continue
        for lang in languages(v):
            p = build_math_prompt("Q?", v, lang)
            t = get_labels(v, lang)
            assert p.count(t["question"]) == 3 and p.endswith(f"Q?\n{t['solution'] if v.cot else t['answer']}"), (name, lang)
            assert ("\\boxed{26}" in p) == (v.answer_format == "boxed")
            assert (t["final"] in p) == v.cot  # CoT examples end with the final-answer label
            assert "{" + "lang" not in p and "{final}" not in p and "{answer}" not in p
    p = build_math_prompt("Q?", V["v2-en_cot"], "vi")
    assert "Write the whole solution in Vietnamese" in p and '"Đáp án cuối cùng:"' in p
    assert "\nĐáp án cuối cùng: 26\n" in p
    assert stop_strings(V["v2-en_cot"], "vi")[0] == "\nCâu hỏi:"


def test_v2_ablations():
    def p(v, lang="vi"):
        return build_math_prompt("Q?", V[v], lang)
    vi_shot, en_shot, zh_shot = "Tom có 3 thùng táo", "Tom has 3 boxes", "汤姆有 3 箱苹果"
    # v3: v2 without the solution language
    assert vi_shot in p("v3-en_cot") and "Câu hỏi: Q?" in p("v3-en_cot") and "Write the whole solution" not in p("v3-en_cot")
    assert "用越南语" not in p("v3-zh_cot_boxed") and "LaTeX" in p("v3-zh_cot_boxed")
    # v4: examples + labels in the instruction language, solution in the problem language
    assert en_shot in p("v4-en_cot") and p("v4-en_cot").endswith("Question: Q?\nSolution:")
    assert "Write the whole solution in Vietnamese" in p("v4-en_cot")
    assert zh_shot in p("v4-zh_cot") and "整个解答过程请用越南语书写" in p("v4-zh_cot")
    # v5: examples in the problem language, labels in the instruction language, solution in English
    assert vi_shot in p("v5-en_cot") and "Question: Tom có" in p("v5-en_cot") and "Write the whole solution in English" in p("v5-en_cot")
    assert "bằng tiếng Anh" in p("v5-native_cot") and "auf Englisch" in p("v5-native_cot_boxed", "de")
    assert "用英语" in p("v5-zh_cot") and "问题：Tom có" in p("v5-zh_cot")
    # v6: examples + labels in the instruction language, no solution language
    assert en_shot in p("v6-en_cot_boxed") and "Write the whole solution" not in p("v6-en_cot_boxed")
    assert zh_shot in p("v6-zh_cot") and "用越南语" not in p("v6-zh_cot")
    # native instruction: instruction language = problem language
    for lang in BASE_LANGUAGES:
        for var in ["cot", "cot_boxed", "direct"]:
            assert p(f"v4-native_{var}", lang) == p(f"v2-native_{var}", lang)
            assert p(f"v6-native_{var}", lang) == p(f"v3-native_{var}", lang)
    # direct answers have no solution language: v3 = v2, v6 = v4
    assert p("v3-en_direct_boxed") == p("v2-en_direct_boxed") and p("v6-zh_direct") == p("v4-zh_direct")
    assert stop_strings(V["v5-en_cot"], "vi")[0] == "\nQuestion:" and stop_strings(V["v3-en_cot"], "vi")[0] == "\nCâu hỏi:"


def test_v7_mgsm():
    for name, v in V.items():
        if v.prompt_set != "v7":
            continue
        for lang in languages(v):
            p = build_math_prompt("Q?", v, lang)
            t = get_labels(v, lang)
            # 8 MGSM exemplars + the problem; their own prefixes and closing sentences are gone
            assert p.count(f"\n{t['question']}") == 9 and p.endswith(f"Q?\n{t['solution'] if v.cot else t['answer']}"), (name, lang)
            assert ("\\boxed{11}" in p) == (v.answer_format == "boxed") and (t["final"] in p) == v.cot
            assert "LaTeX" not in p and "The answer is" not in p and "Step-by-Step Answer" not in p
    assert "Roger hat 5 Tennisbälle" in build_math_prompt("Q?", V["v7-en_cot_boxed"], "de")
    assert build_math_prompt("Q?", V["v7-en_cot_boxed"], "ha").startswith("Solve the following Hausa math problem step by step.")
    assert "\nTambaya: Q?\nAmsa mataki-mataki:" in build_math_prompt("Q?", V["v7-native_cot_boxed"], "ha")
    assert build_math_prompt("Q?", V["v7-en_cot"], "en") == build_math_prompt("Q?", V["v7-native_cot"], "en")
    assert "v7-zh_cot" not in V and stop_strings(V["v7-en_cot_boxed"], "sw")[0] == "\nQuestion:"
