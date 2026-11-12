"""Shared by all prompt sets: language names, answer labels, the PromptVersion type, the helpers that fill an
instruction and lay out the prompt, and the pieces the few-shot sets v2-v6 share (examples, instructions).

Every prompt set module defines INSTRUCTIONS, label_language() and build_prompt(); build_prompt() calls
assemble_prompt() below with its own instructions, label language and (few-shot sets) example language.
"""

from dataclasses import dataclass

LANG_NAMES = {"en": "English", "de": "German", "zh": "Chinese", "uk": "Ukrainian", "vi": "Vietnamese",
              "sw": "Swahili", "ha": "Hausa", "uzn": "Uzbek", "hsb": "Upper Sorbian", "dsb": "Lower Sorbian"}
# Test languages of the MCLM / BenchMAX prompt sets (v1-v6); a set module may define its own LANGUAGES.
BASE_LANGUAGES = ["en", "de", "zh", "uk", "vi"]
# Language names inside an instruction written in a pivot language ("the following Vietnamese math problem").
LANG_NAMES_IN = {
    "en": LANG_NAMES,
    "zh": {"en": "英语", "de": "德语", "zh": "中文", "uk": "乌克兰语", "vi": "越南语"},
}

# Labels the model continues after. Which language's labels a prompt uses is decided by its prompt set.
LABELS = {
    "en": {"question": "Question:", "answer": "Answer:", "solution": "Solution:", "final": "Final answer:"},
    "de": {"question": "Frage:", "answer": "Antwort:", "solution": "Lösung:", "final": "Endergebnis:"},
    "zh": {"question": "问题：", "answer": "答案：", "solution": "解答：", "final": "最终答案："},
    "uk": {"question": "Питання:", "answer": "Відповідь:", "solution": "Розв'язання:", "final": "Остаточна відповідь:"},
    "vi": {"question": "Câu hỏi:", "answer": "Đáp án:", "solution": "Lời giải:", "final": "Đáp án cuối cùng:"},
    # sw / ha / uzn (MGSM, v7): question and solution labels as in the MGSM exemplars
    "sw": {"question": "Swali:", "answer": "Jibu:", "solution": "Jibu la Hatua kwa Hatua:", "final": "Jibu la mwisho:"},
    "ha": {"question": "Tambaya:", "answer": "Amsa:", "solution": "Amsa mataki-mataki:", "final": "Amsa ta ƙarshe:"},
    "uzn": {"question": "Savol:", "answer": "Javob:", "solution": "Bosqichma-bosqich javob:", "final": "Yakuniy javob:"},
    # hsb / dsb (Upper / Lower Sorbian, v7): translated by hand, as their MGSM exemplars (data/test/mgsm/{hsb,dsb}.fewshot.jsonl)
    "hsb": {"question": "Prašenje:", "answer": "Wotmołwa:", "solution": "Wotmołwa krok po kroku:", "final": "Kónčna wotmołwa:"},
    "dsb": {"question": "Pšašanje:", "answer": "Wótegrono:", "solution": "Wótegrono kšac pó kšacu:", "final": "Kóńcne wótegrono:"},
}


@dataclass(frozen=True)
class PromptVersion:
    instruction_lang: str  # "native" (the test language) | "en" | "zh"
    cot: bool
    answer_format: str     # "plain" | "boxed"
    prompt_set: str = "v1"


def instruction_language(version: PromptVersion, test_lang: str) -> str:
    return test_lang if version.instruction_lang == "native" else version.instruction_lang


def instruction_key(version: PromptVersion) -> str:
    """Key into a prompt set's INSTRUCTIONS[lang]: "<direct|cot>_<plain|boxed>"."""
    return f"{'cot' if version.cot else 'direct'}_{version.answer_format}"


def fill_instruction(text: str, version: PromptVersion, test_lang: str, labels: dict) -> str:
    """Fill the placeholders of an instruction:
    {lang}       problem language when it differs from the instruction language ("Vietnamese ", "越南语"), else ""
    {lang_name}  problem language, always ("write the whole solution in Vietnamese")
    {answer} / {final}  the answer labels the prompt uses, so the instruction can say where the answer goes
    """
    instr = instruction_language(version, test_lang)
    names = LANG_NAMES_IN.get(instr, {})
    lang = "" if instr == test_lang else names[test_lang] + ("" if instr == "zh" else " ")
    return (text.replace("{lang}", lang).replace("{lang_name}", names.get(test_lang, ""))
            .replace("{answer}", labels["answer"]).replace("{final}", labels["final"]))


def label(labels: dict, key: str) -> str:
    """A label followed by the text it introduces: no space after a full-width colon."""
    return labels[key] + ("" if labels[key].endswith("：") else " ")


def question_block(question: str, version: PromptVersion, labels: dict) -> str:
    """The problem and the label the model continues after (solution for CoT, answer otherwise)."""
    return f"{label(labels, 'question')}{question}\n{labels['solution'] if version.cot else labels['answer']}"


def example(ex: dict, version: PromptVersion, labels: dict) -> str:
    """One solved example, in exactly the format the model should continue."""
    ans = f"\\boxed{{{ex['answer']}}}" if version.answer_format == "boxed" else ex["answer"]
    if not version.cot:
        return f"{label(labels, 'question')}{ex['question']}\n{label(labels, 'answer')}{ans}"
    return (f"{label(labels, 'question')}{ex['question']}\n{label(labels, 'solution')}{ex['solution']}\n"
            f"{label(labels, 'final')}{ans}")


def assemble_prompt(question: str, version: PromptVersion, test_lang: str, instructions: dict, label_lang: str,
                    example_lang: str | None = None, examples: list[dict] | None = None) -> str:
    """{instruction}\\n\\n[{example 1}\\n\\n{example 2}\\n\\n]{question label} {problem}\\n{solution | answer label}

    instructions: the set's INSTRUCTIONS; label_lang: language of the labels; example_lang: language of the
    FEW_SHOT examples, None for a zero-shot prompt; examples: other examples instead of FEW_SHOT (v7)."""
    labels = LABELS[label_lang]
    text = instructions[instruction_language(version, test_lang)][instruction_key(version)]
    if examples is None:
        examples = [] if example_lang is None else FEW_SHOT[example_lang]
    shots = "".join(example(ex, version, labels) + "\n\n" for ex in examples)
    return f"{fill_instruction(text, version, test_lang, labels)}\n\n{shots}{question_block(question, version, labels)}"


def merge_instructions(*parts: dict) -> dict:
    """{lang: {key: text}} dicts with different keys (e.g. direct + CoT) -> one INSTRUCTIONS dict."""
    return {lang: {k: t for part in parts for k, t in part[lang].items()} for lang in parts[0]}


# ---------------------------------------------------------------- few-shot sets (v2-v6)
# Two solved examples per language. Not taken from any test set. "answer" is the final answer as it is
# written after the final-answer label (plain) or inside \boxed{} (boxed).
FEW_SHOT = {
    "en": [
        {"question": "Tom has 3 boxes with 12 apples in each box. He gives 10 apples to his friends. "
                     "How many apples does Tom have left?",
         "solution": "The 3 boxes contain $3 \\cdot 12 = 36$ apples. After giving away 10 apples, Tom has "
                     "$36 - 10 = 26$ apples left.",
         "answer": "26"},
        {"question": "Find all real numbers $x$ such that $x^2 - 5x + 6 = 0$.",
         "solution": "We factor the left-hand side: $x^2 - 5x + 6 = (x - 2)(x - 3)$. A product is zero exactly when "
                     "one of its factors is zero, so $x - 2 = 0$ or $x - 3 = 0$. Hence $x = 2$ or $x = 3$.",
         "answer": "2, 3"},
    ],
    "de": [
        {"question": "Tom hat 3 Kisten mit je 12 Äpfeln. Er gibt seinen Freunden 10 Äpfel. Wie viele Äpfel hat Tom noch?",
         "solution": "Die 3 Kisten enthalten $3 \\cdot 12 = 36$ Äpfel. Nachdem er 10 Äpfel verschenkt hat, bleiben Tom "
                     "$36 - 10 = 26$ Äpfel.",
         "answer": "26"},
        {"question": "Bestimme alle reellen Zahlen $x$ mit $x^2 - 5x + 6 = 0$.",
         "solution": "Wir faktorisieren die linke Seite: $x^2 - 5x + 6 = (x - 2)(x - 3)$. Ein Produkt ist genau dann null, "
                     "wenn einer der Faktoren null ist, also $x - 2 = 0$ oder $x - 3 = 0$. Somit ist $x = 2$ oder $x = 3$.",
         "answer": "2, 3"},
    ],
    "zh": [
        {"question": "汤姆有 3 箱苹果，每箱 12 个。他送给朋友 10 个苹果。汤姆还剩多少个苹果？",
         "solution": "3 箱苹果共有 $3 \\cdot 12 = 36$ 个。送出 10 个后，汤姆还剩 $36 - 10 = 26$ 个苹果。",
         "answer": "26"},
        {"question": "求所有满足 $x^2 - 5x + 6 = 0$ 的实数 $x$。",
         "solution": "将左边因式分解：$x^2 - 5x + 6 = (x - 2)(x - 3)$。乘积为零当且仅当其中一个因式为零，"
                     "所以 $x - 2 = 0$ 或 $x - 3 = 0$。因此 $x = 2$ 或 $x = 3$。",
         "answer": "2, 3"},
    ],
    "uk": [
        {"question": "Том має 3 ящики, у кожному з яких по 12 яблук. Він дає друзям 10 яблук. "
                     "Скільки яблук залишилося в Тома?",
         "solution": "У 3 ящиках разом $3 \\cdot 12 = 36$ яблук. Після того як Том віддав 10 яблук, у нього залишилося "
                     "$36 - 10 = 26$ яблук.",
         "answer": "26"},
        {"question": "Знайди всі дійсні числа $x$, для яких $x^2 - 5x + 6 = 0$.",
         "solution": "Розкладемо ліву частину на множники: $x^2 - 5x + 6 = (x - 2)(x - 3)$. Добуток дорівнює нулю тоді й "
                     "лише тоді, коли один із множників дорівнює нулю, тому $x - 2 = 0$ або $x - 3 = 0$. Отже, $x = 2$ "
                     "або $x = 3$.",
         "answer": "2, 3"},
    ],
    "vi": [
        {"question": "Tom có 3 thùng táo, mỗi thùng có 12 quả. Tom cho bạn bè 10 quả táo. "
                     "Hỏi Tom còn lại bao nhiêu quả táo?",
         "solution": "3 thùng có tổng cộng $3 \\cdot 12 = 36$ quả táo. Sau khi cho đi 10 quả, Tom còn lại "
                     "$36 - 10 = 26$ quả táo.",
         "answer": "26"},
        {"question": "Tìm tất cả các số thực $x$ thỏa mãn $x^2 - 5x + 6 = 0$.",
         "solution": "Phân tích vế trái thành nhân tử: $x^2 - 5x + 6 = (x - 2)(x - 3)$. Một tích bằng 0 khi và chỉ khi "
                     "một trong các thừa số bằng 0, nên $x - 2 = 0$ hoặc $x - 3 = 0$. Vậy $x = 2$ hoặc $x = 3$.",
         "answer": "2, 3"},
    ],
}

# Instructions shared by the few-shot sets, per instruction language. A set combines the direct instructions with
# one kind of CoT instruction (merge_instructions). {lang_name} / {answer} / {final}: see fill_instruction.

# Direct answers (v2-v6): the answer goes after the answer label, as in the examples.
DIRECT_FEWSHOT = {
    "en": {
        "direct_plain": 'Answer the following {lang}math problem. As in the examples, write only the final answer after '
                        '"{answer}", without any explanation.',
        "direct_boxed": "Answer the following {lang}math problem given in LaTeX format. As in the examples, write only the "
                        'final answer in LaTeX, wrapped in \\boxed{}, after "{answer}", without any explanation.',
    },
    "de": {
        "direct_plain": 'Beantworte die folgende Mathematikaufgabe. Schreibe wie in den Beispielen nur das Endergebnis nach '
                        '"{answer}", ohne Erklärung.',
        "direct_boxed": "Beantworte die folgende in LaTeX formulierte Mathematikaufgabe. Schreibe wie in den Beispielen nur "
                        'das Endergebnis in LaTeX, eingeschlossen in \\boxed{}, nach "{answer}", ohne Erklärung.',
    },
    "zh": {
        "direct_plain": "回答下面的{lang}数学题。请像示例一样，只在“{answer}”之后写出最终答案，不要任何解释。",
        "direct_boxed": "根据下面以 LaTeX 格式给出的{lang}数学题作答。请像示例一样，只在“{answer}”之后写出用 \\boxed{} 包裹的 "
                        "LaTeX 格式最终答案，不要任何解释。",
    },
    "uk": {
        "direct_plain": "Дай відповідь на наступну математичну задачу. Як у прикладах, запиши лише остаточну відповідь після "
                        '"{answer}" без жодних пояснень.',
        "direct_boxed": "Дай відповідь на наступну математичну задачу, подану у форматі LaTeX. Як у прикладах, запиши лише "
                        'остаточну відповідь у форматі LaTeX у \\boxed{} після "{answer}" без жодних пояснень.',
    },
    "vi": {
        "direct_plain": 'Hãy trả lời bài toán sau. Giống như trong các ví dụ, chỉ viết đáp án cuối cùng sau "{answer}", '
                        "không giải thích.",
        "direct_boxed": "Hãy trả lời bài toán sau, được cho dưới dạng LaTeX. Giống như trong các ví dụ, chỉ viết đáp án "
                        'cuối cùng bằng LaTeX, đặt trong \\boxed{}, sau "{answer}", không giải thích.',
    },
}

# CoT, the whole solution in the problem language (v2, v4).
COT_PROBLEM_LANG = {
    "en": {
        "cot_plain": "Solve the following {lang}math problem step by step. Write the whole solution in {lang_name}. "
                     'As in the examples, end with the final answer after "{final}".',
        "cot_boxed": "Solve the following {lang}math problem given in LaTeX format step by step. Write the whole solution "
                     'in {lang_name}, using LaTeX for the math. As in the examples, end with "{final}" followed by the '
                     "final answer in \\boxed{}.",
    },
    "de": {
        "cot_plain": "Löse die folgende Mathematikaufgabe Schritt für Schritt. Schreibe die gesamte Lösung auf Deutsch. "
                     'Gib wie in den Beispielen am Ende das Endergebnis nach "{final}" an.',
        "cot_boxed": "Löse die folgende in LaTeX formulierte Mathematikaufgabe Schritt für Schritt. Schreibe die gesamte "
                     'Lösung auf Deutsch und verwende LaTeX für die Mathematik. Schreibe wie in den Beispielen am Ende "{final}" '
                     "und danach das Endergebnis in \\boxed{}.",
    },
    "zh": {
        "cot_plain": "请逐步解答下面的{lang}数学题，整个解答过程请用{lang_name}书写。请像示例一样，最后在“{final}”之后写出最终答案。",
        "cot_boxed": "根据下面以 LaTeX 格式给出的{lang}数学题逐步推导求解，整个解答过程请用{lang_name}书写，数学部分使用 LaTeX。"
                     "请像示例一样，最后写出“{final}”，并将最终答案包裹在 \\boxed{} 中。",
    },
    "uk": {
        "cot_plain": "Розв'яжи наступну математичну задачу крок за кроком. Пиши весь розв'язок українською мовою. "
                     'Як у прикладах, наприкінці запиши остаточну відповідь після "{final}".',
        "cot_boxed": "Розв'яжи наступну математичну задачу, подану у форматі LaTeX, крок за кроком. Пиши весь розв'язок "
                     "українською мовою, використовуючи LaTeX для математики. Як у прикладах, наприкінці напиши "
                     '"{final}" і остаточну відповідь у \\boxed{}.',
    },
    "vi": {
        "cot_plain": "Hãy giải bài toán sau từng bước một. Viết toàn bộ lời giải bằng tiếng Việt. Giống như trong các "
                     'ví dụ, cuối cùng hãy viết đáp án sau "{final}".',
        "cot_boxed": "Hãy giải bài toán sau, được cho dưới dạng LaTeX, từng bước một. Viết toàn bộ lời giải bằng tiếng "
                     'Việt, dùng LaTeX cho phần toán. Giống như trong các ví dụ, cuối cùng hãy viết "{final}" và đặt '
                     "đáp án cuối cùng trong \\boxed{}.",
    },
}

# CoT without a solution language (v3, v6).
COT_FREE = {
    "en": {
        "cot_plain": 'Solve the following {lang}math problem step by step. As in the examples, end with the final answer '
                     'after "{final}".',
        "cot_boxed": "Solve the following {lang}math problem given in LaTeX format step by step, using LaTeX for the math. "
                     'As in the examples, end with "{final}" followed by the final answer in \\boxed{}.',
    },
    "de": {
        "cot_plain": 'Löse die folgende Mathematikaufgabe Schritt für Schritt. Gib wie in den Beispielen am Ende das '
                     'Endergebnis nach "{final}" an.',
        "cot_boxed": "Löse die folgende in LaTeX formulierte Mathematikaufgabe Schritt für Schritt und verwende LaTeX für "
                     'die Mathematik. Schreibe wie in den Beispielen am Ende "{final}" und danach das Endergebnis in \\boxed{}.',
    },
    "zh": {
        "cot_plain": "请逐步解答下面的{lang}数学题。请像示例一样，最后在“{final}”之后写出最终答案。",
        "cot_boxed": "根据下面以 LaTeX 格式给出的{lang}数学题逐步推导求解，数学部分使用 LaTeX。请像示例一样，最后写出“{final}”，"
                     "并将最终答案包裹在 \\boxed{} 中。",
    },
    "uk": {
        "cot_plain": "Розв'яжи наступну математичну задачу крок за кроком. Як у прикладах, наприкінці запиши остаточну "
                     'відповідь після "{final}".',
        "cot_boxed": "Розв'яжи наступну математичну задачу, подану у форматі LaTeX, крок за кроком, використовуючи LaTeX для "
                     'математики. Як у прикладах, наприкінці напиши "{final}" і остаточну відповідь у \\boxed{}.',
    },
    "vi": {
        "cot_plain": 'Hãy giải bài toán sau từng bước một. Giống như trong các ví dụ, cuối cùng hãy viết đáp án sau "{final}".',
        "cot_boxed": "Hãy giải bài toán sau, được cho dưới dạng LaTeX, từng bước một, dùng LaTeX cho phần toán. Giống như "
                     'trong các ví dụ, cuối cùng hãy viết "{final}" và đặt đáp án cuối cùng trong \\boxed{}.',
    },
}
