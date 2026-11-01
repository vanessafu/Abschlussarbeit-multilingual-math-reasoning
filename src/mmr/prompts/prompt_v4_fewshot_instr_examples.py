"""Prompt set v4: v2 with examples in the instruction language (docs/prompt-v4-fewshot-instr-examples.md).

Examples and labels follow the instruction language (English under an en instruction, Chinese under zh); the CoT
solution must still be written in the problem language, as in v2. Under a native instruction v4 = v2.
"""

from mmr.prompts.utils import (COT_PROBLEM_LANG, DIRECT_FEWSHOT, PromptVersion, assemble_prompt, instruction_language,
                               merge_instructions)

INSTRUCTIONS = merge_instructions(DIRECT_FEWSHOT, COT_PROBLEM_LANG)


def label_language(version: PromptVersion, test_lang: str) -> str:
    return instruction_language(version, test_lang)


def example_language(version: PromptVersion, test_lang: str) -> str:
    return instruction_language(version, test_lang)


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    return assemble_prompt(question, version, test_lang, INSTRUCTIONS, label_language(version, test_lang),
                           example_language(version, test_lang))
