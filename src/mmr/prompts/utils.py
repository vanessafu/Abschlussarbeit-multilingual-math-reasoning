"""Shared by all prompt sets: language names, answer labels, the PromptVersion type, and the helpers
that fill an instruction and lay out the question block."""

from dataclasses import dataclass

LANG_NAMES = {"en": "English", "de": "German", "zh": "Chinese", "uk": "Ukrainian", "vi": "Vietnamese"}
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
