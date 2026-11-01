"""Prompt set v5: v2 with the solution in English (docs/prompt-v5-fewshot-en-solution.md).

Examples in the problem language as in v2, labels in the instruction language, and the CoT instructions require
the whole solution in English.
"""

from mmr.prompts.utils import DIRECT_FEWSHOT, PromptVersion, assemble_prompt, instruction_language, merge_instructions

# CoT, the whole solution in English; otherwise worded as utils.COT_PROBLEM_LANG.
COT_ENGLISH = {
    "en": {
        "cot_plain": "Solve the following {lang}math problem step by step. Write the whole solution in English. "
                     'As in the examples, end with the final answer after "{final}".',
        "cot_boxed": "Solve the following {lang}math problem given in LaTeX format step by step. Write the whole solution "
                     'in English, using LaTeX for the math. As in the examples, end with "{final}" followed by the final '
                     "answer in \\boxed{}.",
    },
    "de": {
        "cot_plain": "Löse die folgende Mathematikaufgabe Schritt für Schritt. Schreibe die gesamte Lösung auf Englisch. "
                     'Gib wie in den Beispielen am Ende das Endergebnis nach "{final}" an.',
        "cot_boxed": "Löse die folgende in LaTeX formulierte Mathematikaufgabe Schritt für Schritt. Schreibe die gesamte "
                     'Lösung auf Englisch und verwende LaTeX für die Mathematik. Schreibe wie in den Beispielen am Ende '
                     '"{final}" und danach das Endergebnis in \\boxed{}.',
    },
    "zh": {
        "cot_plain": "请逐步解答下面的{lang}数学题，整个解答过程请用英语书写。请像示例一样，最后在“{final}”之后写出最终答案。",
        "cot_boxed": "根据下面以 LaTeX 格式给出的{lang}数学题逐步推导求解，整个解答过程请用英语书写，数学部分使用 LaTeX。"
                     "请像示例一样，最后写出“{final}”，并将最终答案包裹在 \\boxed{} 中。",
    },
    "uk": {
        "cot_plain": "Розв'яжи наступну математичну задачу крок за кроком. Пиши весь розв'язок англійською мовою. "
                     'Як у прикладах, наприкінці запиши остаточну відповідь після "{final}".',
        "cot_boxed": "Розв'яжи наступну математичну задачу, подану у форматі LaTeX, крок за кроком. Пиши весь розв'язок "
                     "англійською мовою, використовуючи LaTeX для математики. Як у прикладах, наприкінці напиши "
                     '"{final}" і остаточну відповідь у \\boxed{}.',
    },
    "vi": {
        "cot_plain": "Hãy giải bài toán sau từng bước một. Viết toàn bộ lời giải bằng tiếng Anh. Giống như trong các "
                     'ví dụ, cuối cùng hãy viết đáp án sau "{final}".',
        "cot_boxed": "Hãy giải bài toán sau, được cho dưới dạng LaTeX, từng bước một. Viết toàn bộ lời giải bằng tiếng "
                     'Anh, dùng LaTeX cho phần toán. Giống như trong các ví dụ, cuối cùng hãy viết "{final}" và đặt '
                     "đáp án cuối cùng trong \\boxed{}.",
    },
}

INSTRUCTIONS = merge_instructions(DIRECT_FEWSHOT, COT_ENGLISH)


def label_language(version: PromptVersion, test_lang: str) -> str:
    return instruction_language(version, test_lang)


def example_language(version: PromptVersion, test_lang: str) -> str:
    return test_lang


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    return assemble_prompt(question, version, test_lang, INSTRUCTIONS, label_language(version, test_lang),
                           example_language(version, test_lang))
