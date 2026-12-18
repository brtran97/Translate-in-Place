# Page-level pairwise evaluation: findings

| | |
|---|---|
| Plan | `page_eval_plan.md` (set `b` was added after the first tally, as the plan says) |
| Scripts | `scripts/translation/page_pack.py`, `scripts/translation/page_tally.py` |
| Tables | `results/translation/research/tables/page_eval.json`, `page_eval_b.json` |
| Data | All 84 pages and 626 bubbles of the two held-out works; existing outputs only |
| Judge | Claude subagents, blind A/B; each pair judged in both orders by different subagents |

## Result

A page is a win for the first-listed system if it wins in both orders, or in one order with a tie in the other.

| Comparison | Wins | Losses | Ties | Sign test p | Agreement between orders | Decisive pages decided by a cross-bubble difference |
|---|---:|---:|---:|---:|---:|---:|
| Hy-MT3 ctx vs. plain | **48** | 14 | 22 | < 0.0001 | 0.80 | 31% |
| Hy-MT3 ctx vs. shuf (main) | **35** | 17 | 32 | 0.018 | 0.75 | 27% |
| Hy-MT3 shuf vs. plain (follow-up) | **39** | 20 | 25 | 0.018 | 0.77 | 29% |
| Hy-MT3 ctx vs. Sugoi (control) | **53** | 18 | 13 | < 0.0001 | 0.80 | 17% |

- The judge passed the control: it clearly prefers Hy-MT3 over Sugoi.
- All four results survive a Holm correction over the four tests.
- Raw verdicts lean slightly towards B (A 208, B 245, tie 181). Judging every pair in both orders cancels this.

## What it says

1. **At page level, real context beats shuffled context (35 / 17).** Per-bubble grading could not separate them (9 / 7). The page-level gain is not only the prompt format.
2. **The order is plain < shuf < ctx.**
   - Shuffled context also beats no context (39 / 20), so part of the gain is still the prompt format.
   - Random context does not hurt; it helps less.
   - Measured as net page wins, the format accounts for about half of the ctx-over-plain margin: +19 for shuf over plain, +18 for ctx over shuf, +34 for ctx over plain.
3. **What real context buys.** From the judges' reasons on the ctx-vs-shuf pages:
   - The same pronoun for a character across bubbles (he vs. a drift to they / I / you).
   - The right speaker for a line.
   - Callbacks and set-ups that only make sense together: a running joke, a repeated instruction, a reply that has to match its question.
   - A series term rendered the same way across the page.

   The comparisons with context have a higher share of cross-bubble deciding reasons (27–31%) than the Sugoi control (17%).
4. **Why the per-bubble grading missed it.**
   - It graded 316 of the 626 bubbles.
   - It pooled good with minor.
   - It looked at each bubble alone, so it could not see a pronoun drifting between bubbles or a reply that no longer matches.

## Caveats

- The judge is Claude, not human readers, and is from the same family as the per-bubble grader.
- The judge saw text only, not the page image, and it saw the human references.
- Only one model (Hy-MT3, 7B) and one kind of context (4 previous and 2 next bubbles).
- The two orders agree on 75–80% of pages. Disagreements count as ties, which is conservative.
