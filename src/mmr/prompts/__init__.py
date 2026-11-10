"""All prompt text: math eval prompt sets + the MT training template.

A prompt version is named "<set>-<instruction>_<variant>", e.g. "v1-native_cot_boxed", "v2-en_direct".

    set               "v1" zero-shot (prompt_v1_base_zeroshot.py)
                      "v2" two-shot, reasoning in the problem language (prompt_v2_base_fewshot.py)
                      "v3"-"v6" ablations of v2 (one module each), languages of examples / labels / CoT solution:
                           v3 problem / problem / (not stated)          prompt_v3_fewshot_free_lang.py
                           v4 instruction / instruction / problem       prompt_v4_fewshot_instr_examples.py
                           v5 problem / instruction / English           prompt_v5_fewshot_en_solution.py
                           v6 instruction / instruction / (not stated)  prompt_v6_fewshot_instr_examples_free_lang.py
                      "c1" zero-shot chat (instruct / reasoning models; prompt_c1_chat_zeroshot.py, chat only)
                      "v7" MGSM (en / de / sw / ha) 8-shot with the MGSM train exemplars; examples in the problem
                           language, labels in the instruction language, no solution language
                           (prompt_v7_mgsm_fewshot.py; instruction languages native | en only)
    instruction_lang  "native" (the test language) | "en" | "zh" (pivot instruction for another language)
    cot               False = answer directly | True = step-by-step reasoning first
    answer_format     "plain" | "boxed" (final answer inside \\boxed{})

Shared pieces (language names, answer labels, placeholder filling, prompt layout, few-shot examples and the
instructions several sets use) are in utils.py. To add a prompt set, add a module with INSTRUCTIONS,
label_language() and build_prompt() (via utils.assemble_prompt) and register it in PROMPT_SETS; optionally
LANGUAGES (test languages, default utils.BASE_LANGUAGES) and INSTRUCTION_LANGS (default native | en | zh).
After changing a prompt, regenerate the docs: python scripts/write_prompt_docs.py
"""

import re

from mmr.prompts import (prompt_v1_base_zeroshot, prompt_v2_base_fewshot, prompt_v3_fewshot_free_lang,
                         prompt_v4_fewshot_instr_examples, prompt_v5_fewshot_en_solution,
                         prompt_v6_fewshot_instr_examples_free_lang, prompt_v7_mgsm_fewshot, prompt_c1_chat_zeroshot)
from mmr.prompts.utils import (BASE_LANGUAGES, LABELS, LANG_NAMES, LANG_NAMES_IN, PromptVersion, example,
                               instruction_language)

PROMPT_SETS = {"v1": prompt_v1_base_zeroshot, "v2": prompt_v2_base_fewshot, "v3": prompt_v3_fewshot_free_lang,
               "v4": prompt_v4_fewshot_instr_examples, "v5": prompt_v5_fewshot_en_solution,
               "v6": prompt_v6_fewshot_instr_examples_free_lang, "v7": prompt_v7_mgsm_fewshot,
               "c1": prompt_c1_chat_zeroshot}

_VARIANTS = {  # variant name -> (cot, answer_format)
    "direct":       (False, "plain"),
    "cot":          (True,  "plain"),
    "direct_boxed": (False, "boxed"),
    "cot_boxed":    (True,  "boxed"),
}
PROMPT_VERSIONS = {
    f"{s}-{instr}_{name}": PromptVersion(instr, cot, fmt, s)
    for s, module in PROMPT_SETS.items() for instr in getattr(module, "INSTRUCTION_LANGS", ("native", "en", "zh"))
    for name, (cot, fmt) in _VARIANTS.items()
}


def languages(version: PromptVersion) -> list[str]:
    """Test languages the prompt set of this version supports."""
    return getattr(PROMPT_SETS[version.prompt_set], "LANGUAGES", BASE_LANGUAGES)


def get_labels(version: PromptVersion, test_lang: str) -> dict:
    """The answer labels (question / answer / solution / final) this prompt uses."""
    return LABELS[PROMPT_SETS[version.prompt_set].label_language(version, test_lang)]


def build_math_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    return PROMPT_SETS[version.prompt_set].build_prompt(question, version, test_lang)


def stop_strings(version: PromptVersion, test_lang: str) -> list[str]:
    """Base models keep generating new questions; cut there. Direct answers are one block. Chat-only sets (c1):
    none, the model ends its turn (a reasoning trace may contain blank lines)."""
    if hasattr(PROMPT_SETS[version.prompt_set], "build_messages"):
        return []
    q = get_labels(version, test_lang)["question"]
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


# Few-shot MT for base models (no instruction), X -> English: the FLORES+ chrF++ eval (scripts/flores_coverage.py,
# dev chrF++ for checkpoint selection) and LoRA training (mmr.train, shots: 5) use the same layout.
# FLORES+ code -> language name in the MT prompts (also the languages scripts/download_flores.py fetches)
FLORES_LOW_RESOURCE = {
    "heb_Hebr": "Hebrew",
    "hin_Deva": "Hindi",
    "hau_Latn": "Hausa",
    "npi_Deva": "Nepali",
    "sin_Sinh": "Sinhala",
    "tel_Telu": "Telugu",
    "khm_Khmr": "Khmer",
    "lao_Laoo": "Lao",
    "asm_Beng": "Assamese",
    "guj_Gujr": "Gujarati",
    "uzn_Latn": "Northern Uzbek",
    "kat_Geor": "Georgian",
    "swh_Latn": "Swahili",
}
FLORES_HIGH_RESOURCE = {
    "eng_Latn": "English",
    "deu_Latn": "German",
    "cmn_Hans": "Chinese",
}
FLORES_LANGS = {**FLORES_HIGH_RESOURCE, **FLORES_LOW_RESOURCE}
MT_SHOT = "{src_name}: {src}\n{tgt_name}: {tgt}\n\n"
MT_QUERY = "{src_name}: {src}\n{tgt_name}:"


def build_mt_fewshot_prompt(src: str, shots: list[tuple[str, str]], src_name: str, tgt_name: str = "English") -> str:
    """shots: (source, target) demonstrations. The model continues with " <translation>" and stops at "\n"."""
    prefix = "".join(MT_SHOT.format(src_name=src_name, tgt_name=tgt_name, src=s, tgt=t) for s, t in shots)
    return prefix + MT_QUERY.format(src_name=src_name, tgt_name=tgt_name, src=src)


# Instruct models (model.chat_template: true; Qwen3-4B-Instruct-2507: no thinking block, the chat template adds no
# default system prompt).
#   math (mmr.evaluate):  system = MATH_CHAT_SYSTEM + the few-shot examples of the prompt set (labels as the
#                         prompt version), user = MATH_CHAT_USER[model.chat_user] (problem language) + the test problem
#   MT (mmr.train, scripts/flores_coverage.py, select_mt_checkpoint.py): one user turn = MT_CHAT_INSTRUCTION +
#                         the 5-shot base-model prompt, the assistant answers with the translation only
MATH_CHAT_SYSTEM = ("You are solving a mathematical problem. Reason step by step, then write the final answer "
                    "in \\boxed{{}}, as in the examples.\n\nExamples:\n\n{examples}")
MATH_CHAT_USER = {  # model.chat_user
    "plain": "The following is a {lang_name} math problem.\n\n{question}",
    # MT LoRA models answer the plain user turn with a translation of the problem: state the task in the user turn
    "task": "Solve the following {lang_name} math problem step by step. Do not translate it. Write the final answer "
            "in \\boxed{{}}.\n\n{question}",
}
MT_CHAT_INSTRUCTION = "Translate the last {src_name} sentence into {tgt_name}, as in the examples. Reply with the translation only.\n\n"


CHAT_DATE = "2026-01-01"  # gpt-oss writes today's date into its system message: fixed, so prompts are reproducible


def chat(messages: list[dict], tokenizer, add_generation_prompt: bool = True, **template_kwargs) -> str:
    """Chat messages -> chat-formatted string (ending with the assistant header). template_kwargs go to the chat
    template (gpt-oss: reasoning_effort)."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                         **template_kwargs)
    return re.sub(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {CHAT_DATE}", text)


def chat_completion(messages: list[dict], answer: str, tokenizer, **template_kwargs) -> tuple[str, str]:
    """(prompt, completion) for SFT: the completion is what the chat template writes for an assistant message with
    this content after the assistant header (gpt-oss: "<|channel|>final<|message|>{answer}<|return|>", no
    analysis; Qwen: "{answer}<|im_end|>\n")."""
    prompt = chat(messages, tokenizer, **template_kwargs)
    full = chat(messages + [{"role": "assistant", "content": answer}], tokenizer, add_generation_prompt=False,
                **template_kwargs)
    assert full.startswith(prompt), (prompt[-200:], full[-300:])
    return prompt, full[len(prompt):]


def math_chat_messages(question: str, version: PromptVersion, test_lang: str, user: str = "plain") -> list[dict]:
    """Chat-only sets (c1): their build_messages(). Otherwise few-shot examples in the system turn, only the problem
    in the user turn; prompt sets with their own examples (v7: the 8 MGSM exemplars of the test language) define
    few_shot(lang)."""
    module = PROMPT_SETS[version.prompt_set]
    if hasattr(module, "build_messages"):
        return module.build_messages(question, version, test_lang)
    if not hasattr(module, "few_shot"):
        raise SystemExit(f"model.chat_template: prompt set {version.prompt_set} has no few_shot(); use v7")
    labels = get_labels(version, test_lang)
    shots = "\n\n".join(example(ex, version, labels) for ex in module.few_shot(test_lang))
    return [{"role": "system", "content": MATH_CHAT_SYSTEM.format(examples=shots)},
            {"role": "user", "content": MATH_CHAT_USER[user].format(lang_name=LANG_NAMES[test_lang], question=question)}]


def build_math_chat_prompt(question: str, version: PromptVersion, test_lang: str, tokenizer, user: str = "plain",
                           **template_kwargs) -> str:
    return chat(math_chat_messages(question, version, test_lang, user), tokenizer, **template_kwargs)


def build_mt_chat_prompt(src: str, shots: list[tuple[str, str]], src_name: str, tokenizer,
                         tgt_name: str = "English") -> str:
    text = (MT_CHAT_INSTRUCTION.format(src_name=src_name, tgt_name=tgt_name)
            + build_mt_fewshot_prompt(src, shots, src_name, tgt_name))
    return chat([{"role": "user", "content": text}], tokenizer)


# Zero-shot chat MT (gpt-oss-20b, mmr.train data rows with format: zeroshot_chat): system + one user turn
MT_ZS_SYSTEM = "You are a good translator."
MT_ZS_USER = "Translate the following {src_name} text into {tgt_name}. Reply with the translation only.\n\n{src}"


def mt_zeroshot_messages(src: str, src_name: str, tgt_name: str) -> list[dict]:
    return [{"role": "system", "content": MT_ZS_SYSTEM},
            {"role": "user", "content": MT_ZS_USER.format(src_name=src_name, tgt_name=tgt_name, src=src)}]
