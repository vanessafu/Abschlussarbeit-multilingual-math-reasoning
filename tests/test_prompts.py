from mmr.prompts import PROMPT_VERSIONS, TEXTS, build_math_prompt, stop_strings

V = PROMPT_VERSIONS


def test_all_versions_all_languages_build():
    for v in V.values():
        for lang in TEXTS:
            p = build_math_prompt("Q?", v, lang)
            assert "Q?" in p and "{lang}" not in p


def test_native_vs_english_instruction():
    assert build_math_prompt("Q?", V["v1_native_direct"], "de").startswith("Beantworte")
    p = build_math_prompt("Q?", V["v4_en_direct"], "vi")
    assert p.startswith("Answer the following Vietnamese math problem.")
    assert p.endswith("Question: Q?\nAnswer:")
    assert "the following math problem" in build_math_prompt("Q?", V["v4_en_direct"], "en")


def test_format_instructions():
    assert "\\boxed{}" in build_math_prompt("Q?", V["v2_native_cot_boxed"], "zh")
    assert "\\boxed{}" in build_math_prompt("Q?", V["v3_native_direct_boxed"], "uk")
    assert "\\boxed" not in build_math_prompt("Q?", V["v1_native_direct"], "uk")
    assert '"Final answer:"' in build_math_prompt("Q?", V["v5_en_cot"], "uk")
    assert build_math_prompt("Q?", V["v2_native_cot_boxed"], "zh").endswith("问题：Q?\n解答：")


def test_boxed_versions_mention_latex():
    for lang in TEXTS:
        for v in ["v2_native_cot_boxed", "v3_native_direct_boxed"]:
            assert "LaTeX" in build_math_prompt("Q?", V[v], lang)
        assert "LaTeX" not in build_math_prompt("Q?", V["v1_native_direct"], lang)


def test_stops():
    assert "\n\n" in stop_strings(V["v1_native_direct"], "de")
    assert "\n\n" not in stop_strings(V["v2_native_cot_boxed"], "de")
