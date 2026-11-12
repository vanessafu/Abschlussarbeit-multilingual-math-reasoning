"""Prompt set v7: MGSM 8-shot, for the parallel MGSM test set en / de / sw / ha / uzn (data/test/mgsm/mgsm.jsonl).

Examples: the 8 MGSM train exemplars with their step-by-step solutions, always in the problem language
(data/test/mgsm/<lang>.fewshot.jsonl, made by scripts/prepare_mgsm.py; Hausa fixed by scripts/fix_mgsm_ha.py;
Uzbek (uzn) added as files, a localized translation: names and items adapted, e.g. Janet -> Gulnora; Upper / Lower
Sorbian (hsb / dsb) added as files, translated by hand from the German exemplars, names kept, for PolyMath hsb / dsb).
Their own "Question:" / "Step-by-Step Answer:" prefixes and closing "The answer is N." are replaced by the
prompt's labels and the final-answer line. Labels in the instruction language (as v5 / v6). The CoT
instructions do not state a solution language (as v3 / v6); no LaTeX mentions, MGSM is plain text.
Instruction languages: native | en.
"""

import json
from functools import cache
from pathlib import Path

from mmr.prompts.utils import PromptVersion, assemble_prompt, instruction_language

LANGUAGES = ["en", "de", "sw", "ha", "uzn", "hsb", "dsb"]
INSTRUCTION_LANGS = ("native", "en")
FEW_SHOT_DIR = Path(__file__).resolve().parents[3] / "data" / "test" / "mgsm"

# MGSM exemplar prefixes (question, solution) and closing sentences ("The answer is 11.")
_PREFIXES = {
    "en": ("Question: ", "Step-by-Step Answer: "),
    "de": ("Frage: ", "Schritt-für-Schritt-Antwort: "),
    "sw": ("Swali: ", "Jibu la Hatua kwa Hatua: "),
    "ha": ("Tambaya: ", "Amsa mataki-mataki: "),
    "uzn": ("Savol: ", "Bosqichma-bosqich javob: "),
    "hsb": ("Prašenje: ", "Wotmołwa krok po kroku: "),
    "dsb": ("Pšašanje: ", "Wótegrono kšac pó kšacu: "),
}
_CLOSINGS = {"en": ["The answer is"], "de": ["Die Antwort ist", "Die Antwort lautet"], "sw": ["Jibu ni"],
             "ha": ["Amsar ita ce"], "uzn": ["Javob:"], "hsb": ["Wotmołwa je"], "dsb": ["Wótegrono jo"]}

INSTRUCTIONS = {
    "en": {
        "direct_plain": 'Answer the following {lang}math problem. As in the examples, write only the final answer after '
                        '"{answer}", without any explanation.',
        "direct_boxed": 'Answer the following {lang}math problem. As in the examples, write only the final answer, wrapped '
                        'in \\boxed{}, after "{answer}", without any explanation.',
        "cot_plain": 'Solve the following {lang}math problem step by step. As in the examples, end with the final answer '
                     'after "{final}".',
        "cot_boxed": 'Solve the following {lang}math problem step by step. As in the examples, end with "{final}" followed '
                     'by the final answer in \\boxed{}.',
    },
    "de": {
        "direct_plain": 'Beantworte die folgende Mathematikaufgabe. Schreibe wie in den Beispielen nur das Endergebnis nach '
                        '"{answer}", ohne Erklärung.',
        "direct_boxed": 'Beantworte die folgende Mathematikaufgabe. Schreibe wie in den Beispielen nur das Endergebnis, '
                        'eingeschlossen in \\boxed{}, nach "{answer}", ohne Erklärung.',
        "cot_plain": 'Löse die folgende Mathematikaufgabe Schritt für Schritt. Gib wie in den Beispielen am Ende das '
                     'Endergebnis nach "{final}" an.',
        "cot_boxed": 'Löse die folgende Mathematikaufgabe Schritt für Schritt. Schreibe wie in den Beispielen am Ende '
                     '"{final}" und danach das Endergebnis in \\boxed{}.',
    },
    "sw": {
        "direct_plain": 'Jibu swali lifuatalo la hesabu. Kama katika mifano, andika jibu la mwisho pekee baada ya '
                        '"{answer}", bila maelezo yoyote.',
        "direct_boxed": 'Jibu swali lifuatalo la hesabu. Kama katika mifano, andika jibu la mwisho pekee, ndani ya '
                        '\\boxed{}, baada ya "{answer}", bila maelezo yoyote.',
        "cot_plain": 'Tatua swali lifuatalo la hesabu hatua kwa hatua. Kama katika mifano, malizia kwa jibu la mwisho '
                     'baada ya "{final}".',
        "cot_boxed": 'Tatua swali lifuatalo la hesabu hatua kwa hatua. Kama katika mifano, malizia kwa "{final}" '
                     'ikifuatiwa na jibu la mwisho ndani ya \\boxed{}.',
    },
    "ha": {
        "direct_plain": 'Amsa tambayar lissafi mai zuwa. Kamar yadda yake a cikin misalan, rubuta amsa ta ƙarshe kawai '
                        'bayan "{answer}", ba tare da wani bayani ba.',
        "direct_boxed": 'Amsa tambayar lissafi mai zuwa. Kamar yadda yake a cikin misalan, rubuta amsa ta ƙarshe kawai, '
                        'a cikin \\boxed{}, bayan "{answer}", ba tare da wani bayani ba.',
        "cot_plain": 'Warware tambayar lissafi mai zuwa mataki-mataki. Kamar yadda yake a cikin misalan, ka ƙare da amsa '
                     'ta ƙarshe bayan "{final}".',
        "cot_boxed": 'Warware tambayar lissafi mai zuwa mataki-mataki. Kamar yadda yake a cikin misalan, ka ƙare da '
                     '"{final}" sannan amsa ta ƙarshe a cikin \\boxed{}.',
    },
    "uzn": {
        "direct_plain": 'Quyidagi matematik masalaga javob bering. Misollardagidek, faqat yakuniy javobni "{answer}" dan '
                        'keyin, hech qanday izohsiz yozing.',
        "direct_boxed": 'Quyidagi matematik masalaga javob bering. Misollardagidek, faqat yakuniy javobni \\boxed{} ichida, '
                        '"{answer}" dan keyin, hech qanday izohsiz yozing.',
        "cot_plain": 'Quyidagi matematik masalani bosqichma-bosqich yeching. Misollardagidek, oxirida yakuniy javobni '
                     '"{final}" dan keyin yozing.',
        "cot_boxed": 'Quyidagi matematik masalani bosqichma-bosqich yeching. Misollardagidek, oxirida "{final}" deb yozing '
                     'va yakuniy javobni \\boxed{} ichida bering.',
    },
    "hsb": {
        "direct_plain": 'Wotmołw na slědowacy matematiski nadawk. Napisaj kaž w přikładach jenož kónčnu wotmołwu po '
                        '"{answer}", bjez wujasnjenja.',
        "direct_boxed": 'Wotmołw na slědowacy matematiski nadawk. Napisaj kaž w přikładach jenož kónčnu wotmołwu, w '
                        '\\boxed{}, po "{answer}", bjez wujasnjenja.',
        "cot_plain": 'Rozrisaj slědowacy matematiski nadawk krok po kroku. Podaj kaž w přikładach na kóncu kónčnu '
                     'wotmołwu po "{final}".',
        "cot_boxed": 'Rozrisaj slědowacy matematiski nadawk krok po kroku. Napisaj kaž w přikładach na kóncu "{final}" '
                     'a potom kónčnu wotmołwu w \\boxed{}.',
    },
    "dsb": {
        "direct_plain": 'Wótegroń na slědujucy matematiski nadawk. Napiš ako w pśikładach jano kóńcne wótegrono pó '
                        '"{answer}", bźez wujasnjenja.',
        "direct_boxed": 'Wótegroń na slědujucy matematiski nadawk. Napiš ako w pśikładach jano kóńcne wótegrono, w '
                        '\\boxed{}, pó "{answer}", bźez wujasnjenja.',
        "cot_plain": 'Rozwěž slědujucy matematiski nadawk kšac pó kšacu. Pódaj ako w pśikładach na kóńcu kóńcne '
                     'wótegrono pó "{final}".',
        "cot_boxed": 'Rozwěž slědujucy matematiski nadawk kšac pó kšacu. Napiš ako w pśikładach na kóńcu "{final}" a '
                     'pótom kóńcne wótegrono w \\boxed{}.',
    },
}


@cache
def few_shot(lang: str) -> list[dict]:
    """The 8 MGSM exemplars of a language as {"question", "solution", "answer"} (see the module docstring)."""
    q_prefix, s_prefix = _PREFIXES[lang]
    examples = []
    for line in (FEW_SHOT_DIR / f"{lang}.fewshot.jsonl").read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        q, s = ex["question"].strip(), ex["cot"].strip()
        assert q.startswith(q_prefix) and s.startswith(s_prefix), (lang, ex["id"])
        closing = next((c for c in _CLOSINGS[lang] if s.endswith(f"{c} {ex['answer']}.")), None)
        assert closing, (lang, ex["id"], s[-40:])
        s = s[len(s_prefix):-len(f"{closing} {ex['answer']}.")].strip()
        examples.append({"question": q[len(q_prefix):], "solution": s, "answer": ex["answer"]})
    return examples


def label_language(version: PromptVersion, test_lang: str) -> str:
    return instruction_language(version, test_lang)


def build_prompt(question: str, version: PromptVersion, test_lang: str) -> str:
    return assemble_prompt(question, version, test_lang, INSTRUCTIONS, label_language(version, test_lang),
                           examples=few_shot(test_lang))
