"""All prompt text: math eval prompt sets + the MT training template.

A prompt version is named "<set>-<instruction>_<variant>", e.g. "v1-native_cot_boxed", "v2-en_direct".

    set               "v1" zero-shot (prompt_v1_base_zeroshot.py)
                      "v2" two-shot, reasoning in the problem language (prompt_v2_base_fewshot.py)
                      "v3"-"v6" ablations of v2 (one module each), languages of examples / labels / CoT solution:
                           v3 problem / problem / (not stated)          prompt_v3_fewshot_free_lang.py
                           v4 instruction / instruction / problem       prompt_v4_fewshot_instr_examples.py
                           v5 problem / instruction / English           prompt_v5_fewshot_en_solution.py
                           v6 instruction / instruction / (not stated)  prompt_v6_fewshot_instr_examples_free_lang.py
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

from mmr.prompts import (prompt_v1_base_zeroshot, prompt_v2_base_fewshot, prompt_v3_fewshot_free_lang,
                         prompt_v4_fewshot_instr_examples, prompt_v5_fewshot_en_solution,
                         prompt_v6_fewshot_instr_examples_free_lang, prompt_v7_mgsm_fewshot)
from mmr.prompts.utils import BASE_LANGUAGES, LABELS, LANG_NAMES, LANG_NAMES_IN, PromptVersion, instruction_language

PROMPT_SETS = {"v1": prompt_v1_base_zeroshot, "v2": prompt_v2_base_fewshot, "v3": prompt_v3_fewshot_free_lang,
               "v4": prompt_v4_fewshot_instr_examples, "v5": prompt_v5_fewshot_en_solution,
               "v6": prompt_v6_fewshot_instr_examples_free_lang, "v7": prompt_v7_mgsm_fewshot}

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
    """Base models keep generating new questions; cut there. Direct answers are one block."""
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
