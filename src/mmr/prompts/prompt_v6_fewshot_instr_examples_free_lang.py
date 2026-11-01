"""Prompt set v6: v4 without a solution language (docs/prompt-v6-fewshot-instr-examples-free-lang.md).

Examples and labels follow the instruction language as in v4, but the CoT instructions do not say in which
language to write the solution (as in v3). Under a native instruction v6 = v3; direct versions are v4's.
"""

from mmr.prompts.utils import (COT_FREE, DIRECT_FEWSHOT, PromptVersion, assemble_prompt, instruction_language,
                               merge_instructions)

INSTRUCTIONS = merge_instructions(DIRECT_FEWSHOT, COT_FREE)


def label_language(version: PromptVersion, test_lang: str) -> str:
    return instruction_language(version, test_lang)


def example_language(version: PromptVersion, test_lang: str) -> str:
    return instruction_language(version, test_lang)


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    return assemble_prompt(question, version, test_lang, INSTRUCTIONS, label_language(version, test_lang),
                           example_language(version, test_lang))
