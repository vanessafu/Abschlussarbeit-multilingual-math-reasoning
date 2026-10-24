"""Prompt set v1: zero-shot base prompts (docs/prompt-base-version1.md).

    {instruction}

    {question label} {problem}
    {solution label | answer label}

Labels are in the instruction language. Boxed versions say the problem is given in LaTeX and ask for a
LaTeX answer in \\boxed{}. {lang} is only used by the pivot instructions (en / zh), see utils.fill_instruction.
"""

from mmr.prompts.utils import (LABELS, PromptVersion, fill_instruction, instruction_key, instruction_language,
                               question_block)

# One full instruction per (cot, answer_format) combination: "<direct|cot>_<plain|boxed>".
INSTRUCTIONS = {
    "en": {
        "direct_plain": "Answer the following {lang}math problem. Give only the final answer, without any explanation.",
        "direct_boxed": "Answer the following {lang}math problem given in LaTeX format. Give only the final answer in LaTeX, "
                        "without any explanation, and wrap it in \\boxed{}.",
        "cot_plain": 'Solve the following {lang}math problem step by step. At the end, write the final answer after "Final answer:".',
        "cot_boxed": "Solve the following {lang}math problem given in LaTeX format. Derive the solution step by step in LaTeX, "
                     "and wrap the final answer, written in LaTeX, in \\boxed{}.",
    },
    "de": {
        "direct_plain": "Beantworte die folgende Mathematikaufgabe. Gib nur das Endergebnis ohne Erklärung an.",
        "direct_boxed": "Beantworte die folgende in LaTeX formulierte Mathematikaufgabe. Gib nur das Endergebnis in LaTeX "
                        "ohne Erklärung an und schließe es in \\boxed{} ein.",
        "cot_plain": 'Löse die folgende Mathematikaufgabe Schritt für Schritt. Schreibe am Ende das Endergebnis nach "Endergebnis:".',
        "cot_boxed": "Löse die folgende in LaTeX formulierte Mathematikaufgabe. Leite die Lösung Schritt für Schritt in LaTeX her "
                     "und schließe das Endergebnis, in LaTeX geschrieben, in \\boxed{} ein.",
    },
    "zh": {
        "direct_plain": "回答下面的{lang}数学题。只给出最终答案，不要任何解释。",
        "direct_boxed": "根据下面以 LaTeX 格式给出的{lang}数学题作答。只给出 LaTeX 格式的最终答案，不要任何解释，并将其包裹在 \\boxed{} 中。",
        "cot_plain": "请逐步解答下面的{lang}数学题。最后在“最终答案：”之后写出最终答案。",
        "cot_boxed": "根据下面以 LaTeX 格式给出的{lang}数学题作答。请用 LaTeX 格式逐步推导，并将 LaTeX 格式的最终答案包裹在 \\boxed{} 中。",
    },
    "uk": {
        "direct_plain": "Дай відповідь на наступну математичну задачу. Наведи лише остаточну відповідь без жодних пояснень.",
        "direct_boxed": "Дай відповідь на наступну математичну задачу, подану у форматі LaTeX. Наведи лише остаточну відповідь "
                        "у форматі LaTeX без жодних пояснень і запиши її у \\boxed{}.",
        "cot_plain": "Розв'яжи наступну математичну задачу крок за кроком. Наприкінці запиши остаточну відповідь після "
                     "\"Остаточна відповідь:\".",
        "cot_boxed": "Розв'яжи наступну математичну задачу, подану у форматі LaTeX. Виконай розв'язання крок за кроком у LaTeX "
                     "і запиши остаточну відповідь у форматі LaTeX у \\boxed{}.",
    },
    "vi": {
        "direct_plain": "Hãy trả lời bài toán sau. Chỉ đưa ra đáp án cuối cùng, không giải thích.",
        "direct_boxed": "Hãy trả lời bài toán sau, được cho dưới dạng LaTeX. Chỉ đưa ra đáp án cuối cùng bằng LaTeX, "
                        "không giải thích, và đặt đáp án trong \\boxed{}.",
        "cot_plain": 'Hãy giải bài toán sau từng bước một. Cuối cùng, hãy viết đáp án sau "Đáp án cuối cùng:".',
        "cot_boxed": "Hãy giải bài toán sau, được cho dưới dạng LaTeX. Trình bày lời giải từng bước bằng LaTeX "
                     "và đặt đáp án cuối cùng (viết bằng LaTeX) trong \\boxed{}.",
    },
}


def label_language(version: PromptVersion, test_lang: str) -> str:
    """v1 labels follow the instruction language."""
    return instruction_language(version, test_lang)


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    labels = LABELS[label_language(version, test_lang)]
    text = INSTRUCTIONS[instruction_language(version, test_lang)][instruction_key(version)]
    return f"{fill_instruction(text, version, test_lang, labels)}\n\n{question_block(question, version, labels)}"
