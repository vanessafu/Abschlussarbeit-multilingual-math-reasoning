from mmr.prompts import LABELS, PROMPT_VERSIONS, build_math_prompt, stop_strings

V = PROMPT_VERSIONS


def test_all_versions_all_languages_build():
    for v in V.values():
        for lang in LABELS:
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
    for lang in LABELS:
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
        if v.prompt_set != "v2":
            continue
        for lang in LABELS:
            p = build_math_prompt("Q?", v, lang)
            t = LABELS[lang]  # v2 labels follow the problem language
            assert p.count(t["question"]) == 3 and p.endswith(f"Q?\n{t['solution'] if v.cot else t['answer']}"), (name, lang)
            assert ("\\boxed{26}" in p) == (v.answer_format == "boxed")
            assert (t["final"] in p) == v.cot  # CoT examples end with the final-answer label
            assert "{" + "lang" not in p and "{final}" not in p and "{answer}" not in p
    p = build_math_prompt("Q?", V["v2-en_cot"], "vi")
    assert "Write the whole solution in Vietnamese" in p and '"Đáp án cuối cùng:"' in p
    assert "\nĐáp án cuối cùng: 26\n" in p
    assert stop_strings(V["v2-en_cot"], "vi")[0] == "\nCâu hỏi:"
