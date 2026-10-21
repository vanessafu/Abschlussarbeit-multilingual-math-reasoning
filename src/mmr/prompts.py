"""All prompt text lives here: math eval prompt versions + the MT training template.

A prompt version is a combination of three switches:
    instruction_lang  "native" (the test language) | "en"
    cot               False = answer directly | True = step-by-step reasoning first
    answer_format     "plain" | "boxed" (final answer inside \\boxed{})

To add a new version, add an entry to PROMPT_VERSIONS (e.g. English + CoT + boxed).
To change wording, edit TEXTS (one full instruction per combination).
"""

from dataclasses import dataclass

LANG_NAMES = {"en": "English", "de": "German", "zh": "Chinese", "uk": "Ukrainian", "vi": "Vietnamese"}


@dataclass(frozen=True)
class PromptVersion:
    instruction_lang: str
    cot: bool
    answer_format: str


PROMPT_VERSIONS = {
    "v1_native_direct":       PromptVersion("native", cot=False, answer_format="plain"),
    "v2_native_cot_boxed":    PromptVersion("native", cot=True,  answer_format="boxed"),
    "v3_native_direct_boxed": PromptVersion("native", cot=False, answer_format="boxed"),
    "v4_en_direct":           PromptVersion("en",     cot=False, answer_format="plain"),
    "v5_en_cot":              PromptVersion("en",     cot=True,  answer_format="plain"),
    "v6_en_direct_boxed":     PromptVersion("en",     cot=False, answer_format="boxed"),
    "v7_en_cot_boxed":        PromptVersion("en",     cot=True,  answer_format="boxed"),
}

# One full instruction per (cot, answer_format) combination: "<direct|cot>_<plain|boxed>".
# Boxed versions say the problem is given in LaTeX and ask for a LaTeX answer in \boxed{}.
# {lang} is only used in English instructions: "the following Vietnamese math problem".
TEXTS = {
    "en": {
        "direct_plain": "Answer the following {lang}math problem. Give only the final answer, without any explanation.",
        "direct_boxed": "Answer the following {lang}math problem given in LaTeX format. Give only the final answer in LaTeX, "
                        "without any explanation, and wrap it in \\boxed{}.",
        "cot_plain": 'Solve the following {lang}math problem step by step. At the end, write the final answer after "Final answer:".',
        "cot_boxed": "Solve the following {lang}math problem given in LaTeX format. Derive the solution step by step in LaTeX, "
                     "and wrap the final answer, written in LaTeX, in \\boxed{}.",
        "question": "Question:", "answer": "Answer:", "solution": "Solution:", "final": "Final answer:",
    },
    "de": {
        "direct_plain": "Beantworte die folgende Mathematikaufgabe. Gib nur das Endergebnis ohne Erklärung an.",
        "direct_boxed": "Beantworte die folgende in LaTeX formulierte Mathematikaufgabe. Gib nur das Endergebnis in LaTeX "
                        "ohne Erklärung an und schließe es in \\boxed{} ein.",
        "cot_plain": 'Löse die folgende Mathematikaufgabe Schritt für Schritt. Schreibe am Ende das Endergebnis nach "Endergebnis:".',
        "cot_boxed": "Löse die folgende in LaTeX formulierte Mathematikaufgabe. Leite die Lösung Schritt für Schritt in LaTeX her "
                     "und schließe das Endergebnis, in LaTeX geschrieben, in \\boxed{} ein.",
        "question": "Frage:", "answer": "Antwort:", "solution": "Lösung:", "final": "Endergebnis:",
    },
    "zh": {
        "direct_plain": "回答下面的数学题。只给出最终答案，不要任何解释。",
        "direct_boxed": "根据下面以 LaTeX 格式给出的数学题作答。只给出 LaTeX 格式的最终答案，不要任何解释，并将其包裹在 \\boxed{} 中。",
        "cot_plain": "请逐步解答下面的数学题。最后在“最终答案：”之后写出最终答案。",
        "cot_boxed": "根据下面以 LaTeX 格式给出的数学题作答。请用 LaTeX 格式逐步推导，并将 LaTeX 格式的最终答案包裹在 \\boxed{} 中。",
        "question": "问题：", "answer": "答案：", "solution": "解答：", "final": "最终答案：",
    },
    "uk": {
        "direct_plain": "Дай відповідь на наступну математичну задачу. Наведи лише остаточну відповідь без жодних пояснень.",
        "direct_boxed": "Дай відповідь на наступну математичну задачу, подану у форматі LaTeX. Наведи лише остаточну відповідь "
                        "у форматі LaTeX без жодних пояснень і запиши її у \\boxed{}.",
        "cot_plain": "Розв'яжи наступну математичну задачу крок за кроком. Наприкінці запиши остаточну відповідь після "
                     "\"Остаточна відповідь:\".",
        "cot_boxed": "Розв'яжи наступну математичну задачу, подану у форматі LaTeX. Виконай розв'язання крок за кроком у LaTeX "
                     "і запиши остаточну відповідь у форматі LaTeX у \\boxed{}.",
        "question": "Питання:", "answer": "Відповідь:", "solution": "Розв'язання:", "final": "Остаточна відповідь:",
    },
    "vi": {
        "direct_plain": "Hãy trả lời bài toán sau. Chỉ đưa ra đáp án cuối cùng, không giải thích.",
        "direct_boxed": "Hãy trả lời bài toán sau, được cho dưới dạng LaTeX. Chỉ đưa ra đáp án cuối cùng bằng LaTeX, "
                        "không giải thích, và đặt đáp án trong \\boxed{}.",
        "cot_plain": 'Hãy giải bài toán sau từng bước một. Cuối cùng, hãy viết đáp án sau "Đáp án cuối cùng:".',
        "cot_boxed": "Hãy giải bài toán sau, được cho dưới dạng LaTeX. Trình bày lời giải từng bước bằng LaTeX "
                     "và đặt đáp án cuối cùng (viết bằng LaTeX) trong \\boxed{}.",
        "question": "Câu hỏi:", "answer": "Đáp án:", "solution": "Lời giải:", "final": "Đáp án cuối cùng:",
    },
}


def get_texts(version: PromptVersion, test_lang: str) -> dict:
    """The TEXTS entry used for this (version, test language)."""
    return TEXTS[test_lang if version.instruction_lang == "native" else "en"]


def build_math_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    t = get_texts(version, test_lang)
    # name the problem's language only when instructing in English about a non-English problem
    lang = f"{LANG_NAMES[test_lang]} " if version.instruction_lang == "en" and test_lang != "en" else ""

    key = f"{'cot' if version.cot else 'direct'}_{version.answer_format}"
    instruction = t[key].replace("{lang}", lang)

    sep = "" if t["question"].endswith("：") else " "  # no space after full-width colon
    return (
        f"{instruction}\n\n"
        f"{t['question']}{sep}{question}\n"
        f"{t['solution'] if version.cot else t['answer']}"
    )


def stop_strings(version: PromptVersion, test_lang: str) -> list[str]:
    """Base models keep generating new questions; cut there. Direct answers are one block."""
    q = get_texts(version, test_lang)["question"]
    stops = [f"\n{q}", "\n\n\n"]
    if not version.cot:
        stops.append("\n\n")
    return stops


#  MT training
MT_TEMPLATE = "Translate the following {src_name} text into {tgt_name}.\n{src_name}: {src}\n{tgt_name}:"


def build_mt_example(src: str, tgt: str, src_lang: str, tgt_lang: str) -> dict:
    src_name, tgt_name = LANG_NAMES[src_lang], LANG_NAMES[tgt_lang]
    return {
        "prompt": MT_TEMPLATE.format(src_name=src_name, tgt_name=tgt_name, src=src.strip()),
        "completion": " " + tgt.strip(),
    }
