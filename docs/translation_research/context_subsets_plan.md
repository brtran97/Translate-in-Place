# Context subset analysis: plan (written before any subset result was computed)

**Question.** The held-out pool showed no gain from real over shuffled context (9 fixes / 7 breaks). Most bubbles can be translated on their own, so a context effect could be diluted. On the bubbles that actually need outside information, does real context beat shuffled or no context?

**No new translations.** Only the existing held-out candidates and their blind grades (`judging/final316`, `judging/final316b`, judge j1) are used. The 316 targets were already unsealed, so this is an exploratory, post-hoc analysis. It does not replace the pre-registered tests.

## Subsets

1. **S-label (primary).** Each bubble is labelled blind by a Claude subagent that sees the Japanese target, the same 4 previous and 2 next bubbles the context prompt used, and both human references. It does **not** see any candidate or grade. Fields:
   - `needs_context`: yes only if a competent translator seeing the bubble alone would probably get the meaning wrong or would have to guess.
   - `types`: one or more of referent, sense, continuation, tone, other.
   - `in_text`: whether the 4 + 2 surrounding bubbles contain the missing information (yes / partly / no).

   A second labeller relabels 80 random bubbles, for agreement.
2. **S-label-in-text.** S-label bubbles whose missing information is in the surrounding text (`in_text` = yes or partly). Text context can only help here.
3. **S-pronoun (objective proxy).** The human English reference contains a third-person pronoun (he, she, him, her, his, hers, himself, herself, they, them, their, themselves). Japanese usually leaves these out.
4. **S-referent-error (exploratory, outcome-based).** At least one graded output of any pooled system carries the `referent` tag. This subset is chosen by outcome, so it is reported only as a description.

## Comparisons (paired, on every subset)

- Hy-MT3: ctx vs. shuf (main), ctx vs. plain, shuf vs. plain.
- Distilled Sugoi: ctx2 vs. ctx2_shuf vs. noctx.
- Sugoi as a reference point.
- For each comparison: acceptable rate, fixes / breaks, exact sign test, and the number of outputs with a `referent` tag.

**Reading the result.** Subsets are small, so a non-significant result does not show that there is no effect. A real-over-shuffled gain on S-label-in-text, but not on the other bubbles, would mean that context helps where the text carries the answer. No gain there would mean the model does not use the information even when it is present. A large share of S-label bubbles with `in_text` = no would mean that the missing information is mostly outside the text: speaker identity and the image.
