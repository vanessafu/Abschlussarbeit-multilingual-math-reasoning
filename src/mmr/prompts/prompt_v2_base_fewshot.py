"""Prompt set v2: two-shot base prompts, reasoning in the problem language (docs/prompt-v2-base-few-shot.md).

    {instruction}

    {example 1}

    {example 2}

    {question label} {problem}
    {solution label | answer label}

Examples, labels and the requested solution are in the problem language (also under an en / zh
instruction). The instruction and the examples say where the answer goes: after the final-answer label
(CoT) or the answer label (direct), inside \\boxed{} for the boxed versions. Examples and instructions are
shared with v3-v6 (utils.py: FEW_SHOT, DIRECT_FEWSHOT, COT_PROBLEM_LANG).
"""

from mmr.prompts.utils import COT_PROBLEM_LANG, DIRECT_FEWSHOT, PromptVersion, assemble_prompt, merge_instructions

# One full instruction per (cot, answer_format) combination: "<direct|cot>_<plain|boxed>".
INSTRUCTIONS = merge_instructions(DIRECT_FEWSHOT, COT_PROBLEM_LANG)


def label_language(version: PromptVersion, test_lang: str) -> str:
    """v2 labels follow the problem language, since examples and solution are written in it."""
    return test_lang


def example_language(version: PromptVersion, test_lang: str) -> str:
    return test_lang


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    return assemble_prompt(question, version, test_lang, INSTRUCTIONS, label_language(version, test_lang),
                           example_language(version, test_lang))
