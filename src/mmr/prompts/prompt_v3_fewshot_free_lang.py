"""Prompt set v3: v2 without a solution language (docs/prompt-v3-fewshot-free-lang.md).

Examples and labels in the problem language as in v2, but the CoT instructions do not say in which language to
write the solution. Direct versions are the same as v2's.
"""

from mmr.prompts.utils import COT_FREE, DIRECT_FEWSHOT, PromptVersion, assemble_prompt, merge_instructions

INSTRUCTIONS = merge_instructions(DIRECT_FEWSHOT, COT_FREE)


def label_language(version: PromptVersion, test_lang: str) -> str:
    return test_lang


def example_language(version: PromptVersion, test_lang: str) -> str:
    return test_lang


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    return assemble_prompt(question, version, test_lang, INSTRUCTIONS, label_language(version, test_lang),
                           example_language(version, test_lang))
