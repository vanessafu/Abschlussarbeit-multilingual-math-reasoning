# M-IMO Multilingual Consistency Audit and Revision Log

## 1. Processing Instructions

**Model:** Claude Opus 5.5  
**Thinking Level:** Medium

**Prompt:**

> Analyze whether the same mathematical problem is stated identically across different languages. I want to standardize the problem statements across languages while ensuring that backslashes (`\`) are escaped correctly (for example, `\\frac` where appropriate).
>
> Provide an analysis, followed by the following three outputs:
>
> 1. **Corrected translations:** Identify inaccurate translations, correct them to ensure that each problem statement is a faithful ground truth (GT), and provide the final corrected versions.
> 2. **Unified LaTeX JSONL:** Provide a JSONL file in which the corrected problem statements are consistently formatted using LaTeX.
> 3. **Math-only LaTeX JSONL:** Provide a JSONL file in which only mathematical expressions use LaTeX, while the surrounding text remains in plain text.

## 2. Summary of Changes

The multilingual consistency audit identified several semantic errors, mistranslations, and formatting inconsistencies. Problem `m-imo-20` was also removed because it is a proof problem, but the answer provided in the dataset does not address the problem. Its answer cannot be used for meaningful automatic evaluation.

**Reference standard:** The official English IMO problem statements are the primary reference. The `en` field follows the official statements, apart from a few formatting issues. The German (`de`) field serves as a secondary reference.

### Output Files

#### `m-imo.v1_fixed.jsonl`

Contains minimal modifications to the original file. Only problematic fields are replaced, using the corrected versions from v3. All other fields are preserved verbatim.

#### `m-imo.v2_full_latex.jsonl`

All 135 problem statements are rewritten using a consistent LaTeX format:

- Inline mathematical expressions use `$...$`.
- Display equations use `\[...\]`.
- Defined terms use `\emph{...}`.
- Lists of conditions use `itemize` or `enumerate`, with labels such as `\item[(i)]`.
- Paragraphs are separated by blank lines.
- Display equations are identical character-for-character across languages.
- Mathematical notation is standardized, including `\le`, `\ge`, `\ne`, `\mathbb{N}`, `\mathbb{R}`, `\gcd`, `(0, \infty)`, and `45^\circ`.
- Answers are also converted to LaTeX.

#### `m-imo.v3_math_latex.jsonl`

Contains the same mathematical content as v2, but only mathematical expressions use LaTeX (`$...$` and `$$...$$`).

- Formatting commands such as `\emph`, `itemize`, and `enumerate` are removed from the prose.
- Chinese terminology is enclosed in Chinese quotation marks.
- Lists use plain-text formats such as `- ...` and `(i) ...`.

### Validation

- All three files are valid JSONL.
- All 941 formula fragments in v2 and v3, including formulas in answers, were successfully parsed by KaTeX without errors.
- Display equations are identical character-for-character across all languages for each problem.

## 3. Detailed Revision Log

The following table documents the identified issues and the corresponding corrections.

| Problem ID | Field | Issue Category | Problem and Correction |
|---|---|---|---|
| `m-imo-0` | `uk` | Semantic error | "кратне число сторін" (a multiple number of sides) should be "непарну кількість сторін" (an odd number of sides). "поділяють множину P" should be "межу P" (the boundary of P). The condition specifying 2003 diagonals was missing. |
| `m-imo-1` | `uk` | Formatting | Removed original contest problem-number prefixes, such as "Задача 2.", "Aufgabe 4.", and "Bài 3.". |
| `m-imo-2` | `uk` | Semantic error | The equation was incorrectly changed to `1 + x^2 + 2^{x+1} = y^2`. The original equation is `1 + 2^x + 2^{2x+1} = y^2`. Also removed original contest problem-number prefixes. |
| `m-imo-3` | `vi` | Wording/Terminology | Corrected the misspelling "họp của chúng" to "hợp", meaning their union. Also removed original contest problem-number prefixes. |
| `m-imo-4` | `de` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-4` | `uk` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-5` | `zh` | Semantic error | The translation was truncated and contained only the first half of the problem. The definitions of N and M and the instruction to find N/M were missing, making the problem impossible to solve as stated. |
| `m-imo-5` | `de` | Wording/Terminology | Corrected the incomplete phrase "von nach aus" to "von an nach aus". Revised the condition defining M to match the English statement's "ever switched on" condition. Also removed original contest problem-number prefixes. |
| `m-imo-5` | `vi` | Wording/Terminology | The phrase "công tắc ... được bật" literally means "is switched on", which confuses the operation of switching a state (toggling) with turning something on. Replaced it with "trạng thái ... được thay đổi" (the state is changed). |
| `m-imo-5` | `uk` | Formatting | Fixed unmatched braces in `\text{...}`, which prevented LaTeX parsing. Replaced numerous abbreviations such as "увімкн./вимкн." with clearer wording. Also removed original contest problem-number prefixes. |
| `m-imo-6` | `en` | Formatting | Mathematical expressions were not enclosed in `$...$`. |
| `m-imo-6` | `uk` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-7` | `en` | Formatting | The three side lengths were embedded in malformed text and formula fragments, such as `, a, , \ f(b) ... \ (A \ triangle \ is ...)`. Reorganized the statement and separated prose from mathematical expressions. |
| `m-imo-7` | `uk` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-7` | `zh` | Formatting | Removed unnecessary `\(...\)` markers. |
| `m-imo-8` | `de` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-8` | `uk` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-8` | `vi` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-9` | `zh` | Semantic error | The divisibility relation in the condition involving `a_i + a_j` and `s_A` was lost. The resulting condition was mathematically meaningless. |
| `m-imo-9` | `uk` | Wording/Terminology | The symbols `s_A` and `n_A` were incorrectly written as `s_4` and `n_4`. |
| `m-imo-10` | `answer` | Semantic/Formatting error | The original answer `(2n − 1)!!` contained the Unicode minus sign U+2212. This could cause string-comparison failures. Replaced it with a consistent minus character. |
| `m-imo-10` | `zh` | Wording/Terminology | Replaced "实现通过一步操作逐个..." with "通过 n 步操作逐个..." (one by one through n operations). Standardized "秤" as "天平" (balance scale). |
| `m-imo-11` | `zh` | Semantic error | The second equation, `1/3^{a_1} + 2/3^{a_2} + ... + n/3^{a_n} = 1`, was missing. With only the first equation, arbitrary values of n could satisfy the statement, changing the answer completely. |
| `m-imo-12` | `vi` | Wording/Terminology | The causal relationship was reversed in "Mặt phẳng được phân chia thành các miền thì ta kẻ...". Revised it to state that drawing lines divides the plane into regions. |
| `m-imo-12` | `zh` | Wording/Terminology | Corrected "在平面上由出" to "画出". Rewrote the malformed clause "如果一组直线的每个哥伦比亚点集满足" to correct the subject and meaning. |
| `m-imo-14` | `answer` | Semantic error | The problem asks for ordered triples, so the answer must include all permutations. |
| `m-imo-14` | `zh` | Semantic error | The problem was incorrectly rewritten as the proportion `(ab-c)/(bc-a) = (bc-a)/(ca-b)`. The phrase "2 的分量" was meaningless. Corrected the condition to state that `ab-c`, `bc-a`, and `ca-b` are all powers of 2. |
| `m-imo-14` | `vi` | Wording/Terminology | The expression "có dạng 2^k, với n là..." used inconsistent variables. Corrected it to use `2^n`. Also removed original contest problem-number prefixes. |
| `m-imo-15` | `vi` | Formatting | Removed the unnecessary `\với` command. Also removed original contest problem-number prefixes. |
| `m-imo-16` | `uk` | Wording/Terminology | "тенденційною" means "biased" or "having a tendency" and is not an appropriate translation of "fragrant". Replaced it with "запашною". Also removed original contest problem-number prefixes. |
| `m-imo-16` | `zh` | Wording/Terminology | Corrected "劳香集" to "芳香集". Restored the missing variable `b` in the question asking for the smallest positive integer. |
| `m-imo-16` | `de` | Formatting | Removed literal `\n\n` and `\n` sequences from the text and handled paragraph breaks consistently. |
| `m-imo-17` | `uk` | Semantic error | "рівняння ... ще має дійсних коренів" means that the equation still has real roots, contradicting the original problem. Corrected it to "не має дійсних коренів" (has no real roots). Also removed original contest problem-number prefixes. |
| `m-imo-17` | `zh` | Semantic error | Corrected "没有穷数根" to "没有实数根" (has no real roots). Restored the missing variable `k` in the question asking for the smallest positive integer. |
| `m-imo-17` | `vi` | Wording/Terminology | Corrected the misspelling "nếu trên" to "nêu trên". |
| `m-imo-17` | `de` | Formatting | Removed literal `\n\n` and `\n` sequences from the text and handled paragraph breaks consistently. |
| `m-imo-18` | `zh` | Wording/Terminology | Corrected the corrupted phrase "设只是全体实数构成的集合" to a proper definition of `\mathbb{R}` as the set of real numbers. |
| `m-imo-18` | `uk` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-18` | `vi` | Formatting | Fixed unmatched braces in `\text{...}`. Also removed original contest problem-number prefixes. |
| `m-imo-19` | `zh` | Semantic error | Corrected "距离都不等于 5" to "距离都不等于 √5". |
| `m-imo-19` | `de` | Formatting | Replaced `\newline`-based paragraph separation and literal `\n` sequences with consistent paragraph formatting. |
| `m-imo-19` | `en` | Formatting | Removed literal `\n` sequences from the text and handled paragraph breaks consistently. |
| `m-imo-19` | `vi` | Formatting | Replaced `\newline`-based paragraph separation and literal `\n` sequences with consistent paragraph formatting. |
| `m-imo-20` | `answer` | Semantic error | This is a proof problem (IMO 2019 Problem 6), but the original answer, `f(x)=0, f(x)=2x+k`, belongs to IMO 2019 Problem 1. Since no comparable answer is available for this proof problem, the answer was set to `null`. The problem should be excluded from automatic evaluation or scored separately. |
| `m-imo-20` | `vi` | Semantic error | Replaced `ω_1` with `I` in the phrase "Gọi ω_1 là tâm đường tròn nội tiếp", because the subsequent text uses `I`. Restored the missing condition that the triangle is acute (`nhọn`). Removed literal `\n` sequences. |
| `m-imo-20` | `zh` | Wording/Terminology | Corrected the ungrammatical phrase "与 ω 的另一点交点". Removed literal `\n` sequences. |
| `m-imo-20` | `de` | Formatting | Removed the unnecessary wrapper around the entire problem in `\text{...}`. Removed original contest problem-number prefixes and literal `\n` sequences. |
| `m-imo-20` | `en` | Formatting | Removed literal `\n` sequences from the text. |
| `m-imo-20` | `uk` | Formatting | Removed literal `\n` sequences from the text. |
| `m-imo-21` | `zh` | Semantic error | The translation described an entirely different problem: IMO 2019 Problem 3, a proof problem about social networks. Replaced it with the correct statement involving `k! = (2^n-1)(2^n-2)...(2^n-2^{n-1})`. |
| `m-imo-21` | `de` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-22` | `zh` | Semantic error | Corrected multiple errors and corrupted phrases, including "中间不留停在他车站" and "两个起点...大小杂志也互不相同". Replaced "通过该公司的一个缆车" with "一部或多部" (one or more cable cars). Corrected the requested result from "two cars simultaneously connecting two companies" to "two stations". |
| `m-imo-22` | `vi` | Wording/Terminology | Removed the redundant wording in "nhỏ nhất k cho sao cho". |
| `m-imo-22` | `uk` | Formatting | Removed the unnecessary `\text{...}` wrapper around the entire problem. Corrected "Будем" to "Будемо". Also removed original contest problem-number prefixes. |
| `m-imo-23` | `zh` | Semantic error | Changed "都存在一个 y" (there exists a y) to "恰好存在一个 y" (there exists exactly one y), restoring the uniqueness condition central to the problem. Changed `< 2` to `≤ 2`. |
| `m-imo-23` | `en` | Formatting | Mathematical expressions were not enclosed in `$...$`. |
| `m-imo-23` | `uk` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-24` | `uk` | Formatting | Removed original contest problem-number prefixes. |
| `m-imo-25` | `uk` | Wording/Terminology | Corrected "Нордунічним" to "Нордичним", "долинною" to "долиною", and standardized "підіймом" as "підйомом". Also removed original contest problem-number prefixes. |
| `m-imo-25` | `vi` | Wording/Terminology | "cao nguyên Nordic" means "Nordic Plateau", which is incorrect in this context. Replaced it with "hình vuông Bắc Âu" (Nordic square). |
| `m-imo-25` | `zh` | Wording/Terminology | Standardized the terminology for "uphill route/path" throughout the problem. |
| `m-imo-26` | `uk` | Semantic error | The entire statement had been replaced by unrelated material covering IMO 2024 Problems 4, 5, and 6, along with contest instructions. Restored the correct problem statement. Also removed original contest problem-number prefixes and literal `\n` sequences. |
| `m-imo-26` | `en` | Wording/Terminology | Changed `n > N` to the official statement's `n ≥ N` to match the German and Vietnamese versions. Although mathematically equivalent in this context, the notation was standardized for consistency. Replaced `gcd` with `\gcd`. |
| `m-imo-26` | `zh` | Wording/Terminology | Changed `n > N` to `n ≥ N` to match the other language versions. |

## 4. General Conclusions

The audit identified three main categories of inconsistencies:

1. **Semantic errors:** Some translations changed mathematical conditions, omitted essential information, or replaced the original problem with an unrelated one.
2. **Wording and terminology errors:** Several translations contained incorrect terminology, inconsistent variables, grammatical errors, or ambiguous expressions.
3. **Formatting inconsistencies:** The dataset contained malformed LaTeX, unmatched braces, inconsistent mathematical delimiters, literal newline escape sequences, and unnecessary contest problem-number prefixes.

The three output files serve different purposes:

- **v1:** Preserves the original dataset structure and minimizes changes, making it suitable for reviewing corrections against the source data.
- **v2:** Provides fully standardized LaTeX formatting, suitable for workflows that require consistent mathematical typesetting.
- **v3:** Keeps prose largely in plain text while standardizing mathematical expressions, making it suitable for multilingual text processing and downstream model evaluation.

The validation results confirm that all three files are valid JSONL and that all 941 formula fragments in v2 and v3 parse successfully with KaTeX. The display equations are also consistent across languages for each problem.

**Important evaluation consideration:** Problem `m-imo-20` should not be included in answer-based automatic evaluation because its reference answer does not correspond to the proof problem. Its evaluation should be handled separately.