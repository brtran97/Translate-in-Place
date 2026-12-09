# Held-out translation test: frozen before looking at held-out grades

Written 2026-12-08, after the dev150 judging and before any held-out candidate was graded or read.
Everything below was chosen on the three development works (balloon_dream, boureisougi, rasetugari).

## Test set

The 316 frozen targets of the archived five-way comparison (`configs/baselines/translation/context_{tencho_isoro,tojime_no_siora}_final.json`): two held-out works, 66 pages. Human Japanese input.

## Evaluation

Pooled blind grading (`scripts/translation/judge_pack.py`): every distinct candidate string of the pooled systems is graded once, shuffled, with no system names, by Claude subagents following `RUBRIC.md` (good / minor / major / invalid). Acceptable = good or minor. A second independent judge grades a subset to report agreement. Paired comparisons against Sugoi: fixes, breaks, exact sign test, page-clustered bootstrap 95% CI of the acceptable-rate gap. Layout: share of bubbles whose text would need a font below 12 px (`length_fit.py`). chrF and COMET are reported but are not decision metrics (on dev they ranked Sugoi above Hy-MT3 with context, while the blind grades showed the opposite).

## Frozen systems and methods

| Name | What | Frozen settings |
|---|---|---|
| `sugoi` | MIT Sugoi V4, archived config | beam 5, repetition penalty 3 (reproduces the archive exactly) |
| `hymt3_plain` | Hy-MT3-7B Q4_K_M, target bubble only | model card default prompt, greedy |
| `hymt3_ctx` | Hy-MT3-7B with 4 previous + 2 following bubbles as background | `generate_llm.py` CTX prompt, greedy |
| `hymt3_shuf` | same prompt, context from a random other page of the same work | control for the context content |
| `qwen3_ctx` | Qwen3-8B Q4_K_M with the same context, non-thinking | `generate_llm.py --instruct` |
| `mbr_all_ctx` | COMET-MBR over {sugoi, hymt3_ctx, qwen3_ctx} | wmt22-comet-da utility, each system output one pseudo-reference |
| `fit_mbr_all_ctx` | same, restricted to candidates that fit the bubble at >= 12 px when at least one does | threshold fixed at 12 px a priori |
| `sugoift_*` | Sugoi fine-tuned on Hy-MT3-with-context translations of Manga109 dialogue (distillation) | settings fixed on dev before the held-out run; listed in the findings |

## Hypotheses and the comparisons that test them

1. **H1, generator:** `hymt3_ctx` is more often acceptable than `sugoi` (dev: 88.0% vs 78.7%).
2. **H2, context content:** `hymt3_ctx` beats `hymt3_shuf` (dev: 88.0% vs 85.3%, not significant; we expect a small or null effect).
3. **H3, selection + layout:** `fit_mbr_all_ctx` is at least as acceptable as `sugoi` and needs small fonts less often (dev: 87.3% vs 78.7%; 11.3% vs 18.7%).
4. **H4, distillation:** the best dev student beats `sugoi`, and with context it beats the same student given shuffled context.

A hypothesis counts as supported on held-out if the gap is in the predicted direction with a 95% CI that excludes zero (H1, H3 acceptability, H4) or, for the layout half of H3, a lower small-font share.
