"""Prompt set c1: zero-shot chat prompt for instruct / reasoning models (model.chat_template: true; gpt-oss-20b).
No examples. Only cot_boxed is defined (c1-native_cot_boxed, c1-en_cot_boxed).

    system  native: "You are solving a mathematical problem. Reason step by step, then write the final answer in
                     $\\boxed{}$."  (reasoning language not stated)
            en:     the same with "Reason step by step in English"
    user    instruction naming the problem language (English) + the problem in the test language

gpt-oss: the system text goes into the developer message ("# Instructions"); the chat template writes its own
system message (reasoning effort: model.chat_template_kwargs.reasoning_effort).
"""

from mmr.prompts.utils import LANG_NAMES, PromptVersion

LANGUAGES = ["en", "de", "sw", "uzn", "hsb", "dsb", "ha"]
INSTRUCTION_LANGS = ("native", "en")
INSTRUCTIONS = {}  # chat only, see SYSTEM / USER

SYSTEM = {
    "native": "You are solving a mathematical problem. Reason step by step, then write the final answer in "
              "$\\boxed{}$.",
    "en": "You are solving a mathematical problem. Reason step by step in English, then write the final answer in "
          "$\\boxed{}$.",
}
USER = "Solve the following {lang_name} math problem. Write the final answer in $\\boxed{{}}$.\n\n{question}"


def label_language(version: PromptVersion, test_lang: str) -> str:
    return "en"  # no labels in the prompt; used only by the answer-extraction fallbacks


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    raise SystemExit("prompt set c1 is chat-only: set model.chat_template=true")


def build_messages(question: str, version: PromptVersion, test_lang: str) -> list[dict]:
    if not (version.cot and version.answer_format == "boxed"):
        raise SystemExit("prompt set c1 defines only cot_boxed")
    return [{"role": "system", "content": SYSTEM[version.instruction_lang]},
            {"role": "user", "content": USER.format(lang_name=LANG_NAMES[test_lang], question=question)}]
