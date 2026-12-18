# Context subset analysis: findings

Plan: `context_subsets_plan.md` (written before the subsets were computed).
Script: `scripts/translation/context_subsets.py`.
Table: `results/translation/research/tables/context_subsets.json`.

No new translations were made. The analysis uses the held-out j1 grades and blind context-need labels (`scripts/translation/context_pack.py`). The full-set numbers match the earlier analysis: Hy-MT3 plain / shuf / ctx = 85.1 / 87.3 / 88.0%, and the distilled Sugoi = 85.1 / 84.8 / 85.4%.

## Labels

- **How many bubbles need context:** 42 of 316 (13%), labelled blind to candidates and grades.
  - By type: referent 30, continuation 12, sense 7, other 1.
- **Is the missing information in the surrounding text** (4 bubbles before, 2 after)?
  - Yes: 29. Partly: 10. No: 3.
  - The labeller saw the human references, which may make the information look easier to find than it is.
- **Second labeller** (80 bubbles):
  - Agreed on `needs_context` for 95% of bubbles (κ = 0.69). The second labeller was stricter (5 vs. 9 true).
  - Agreed on `in_text` for only 3 of the 5 bubbles both marked true.

## Acceptable rate (%)

| Subset | n | Sugoi | Hy-MT3 plain | shuf | ctx | Student none | shuf | ctx2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 316 | 79.4 | 85.1 | 87.3 | 88.0 | 85.1 | 84.8 | 85.4 |
| needs context | 42 | 57.1 | 66.7 | 69.0 | 69.0 | 66.7 | 66.7 | 69.0 |
| needs context, info in text | 39 | 56.4 | 66.7 | 69.2 | 71.8 | 66.7 | 66.7 | 69.2 |
| does not need context | 274 | 82.8 | 88.0 | 90.1 | 90.9 | 88.0 | 87.6 | 88.0 |
| type referent | 30 | 53.3 | 63.3 | 66.7 | 66.7 | 60.0 | 60.0 | 63.3 |
| pronoun in reference | 41 | 65.9 | 61.0 | 65.9 | 65.9 | 63.4 | 61.0 | 63.4 |

Paired comparisons on the bubbles that need context (n = 42). Nothing is significant:

| Comparison | Fixes / breaks |
|---|---|
| ctx vs. shuf | 1 / 1 |
| ctx vs. plain | 4 / 3 |
| ctx vs. plain, info in text only (n = 39) | 4 / 2 |
| ctx vs. shuf, info in text only (n = 39) | 1 / 0 |

The full-set gain of ctx over plain (18 / 9) comes mostly from bubbles that do **not** need context: 14 / 6 there, against 4 / 3 on the bubbles that do. Referent errors on the 30 referent-type bubbles: plain 9, shuf 8, ctx 8.

## What this says

1. **Context matters for few bubbles, but they hold a large share of the errors.**
   - They are 13% of the bubbles, but Hy-MT3 ctx gets about a third of them wrong.
   - Hy-MT3 ctx is wrong on 38 bubbles; 13 of those (34%) need context.
   - If those 13 were fixed, the acceptable rate would rise from 88.0% to about 92%. That is the ceiling for any context method on this set.
2. **The model does not use context even when the answer is in the text.**
   - On the 39 bubbles whose missing information is in the provided lines, real context does not beat shuffled context (1 / 0).
   - The referent errors that context should fix do not drop.
   - So the limit is mostly how this 7B model uses the prompt, not missing information. This is the labeller's view; `in_text` agreement was low.
3. **The gain from context is a prompt-format effect.**
   - Most of the 3-point gain comes from bubbles that need no context.
   - Shuffled context gives most of it too.
4. **Pronouns are a weak spot for every system.**
   - On bubbles whose reference has a third-person pronoun, Hy-MT3 ctx (65.9%) is no better than Sugoi (65.9%). Hy-MT3 plain is lower (61.0%).
5. **The test has little power.** With 42 bubbles, a few points of real effect cannot be detected.
   - A larger test set built only from bubbles that need context would answer the question directly.
   - The same labelling packet could build one from the dev works or Manga109.

## Caveats

- The analysis is post hoc on an unsealed set.
- Labels come from Claude subagents (κ = 0.69 against a second labeller).
- Grades come from the same LLM family.
- Subsets are small and the comparisons are not corrected for multiple tests.
