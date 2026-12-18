# Page-level pairwise evaluation: plan (written before any page judgment)

**Question.** Per-bubble grading cannot see qualities that only show when a page is read as a whole: consistent names, pronouns and terms, character voice, and split sentences reading smoothly. Does real context make whole pages read better, and is that gain more than the prompt-format effect?

**Data.** Every translatable bubble on all 84 pages of the two held-out works (626 bubbles). Each system already has an output for every bubble, so no new translations are made. The pages are not all from the 316 graded targets, so this is a new measurement on the same works.

## Comparisons (page pairs)

1. **Hy-MT3 ctx vs. Hy-MT3 plain.** Context vs. none.
2. **Hy-MT3 ctx vs. Hy-MT3 shuf (main).** Real vs. shuffled context, the placebo. A real page-level context effect must show up here.
3. **Hy-MT3 ctx vs. Sugoi.** Positive control. It should strongly favour Hy-MT3; if it does not, the judge is not sensitive.

A pair in which both versions are identical on every bubble counts as a tie and is not judged.

## Judge

- One Claude subagent reads a packet of page pairs. For each bubble in reading order it sees the Japanese, the human English and Chinese references (for meaning only), and the two English versions A and B.
- It picks the page that reads better as an English manga page: meaning, consistency across bubbles, flow of split sentences, natural dialogue, tone. It answers with A, B or tie, plus margin (clear or slight).
- It also reports `cross_bubble`: whether the deciding difference only shows when the bubbles are read together.
- Systems are never named. A/B is random. Each packet holds pairs from all three comparisons mixed together, and contains a page at most once.

## Position bias

Every pair is judged twice, in opposite A/B order, by different subagents.

| Wave 1 | Wave 2 | Final result |
|---|---|---|
| X wins | X wins | X wins |
| X wins | tie | X wins |
| X wins | other system wins | tie |

## Statistics

- Wins / losses / ties per comparison.
- Exact two-sided sign test over the pages that were not ties.
- Share of decisive pages where `cross_bubble` = true.
- Agreement between the two waves.

## Follow-up added after the first tally (set `b`)

The first tally showed real context beating shuffled context (35 / 17). That can mean two things: real context helps, or random context misleads the model. To tell them apart, **Hy-MT3 shuf vs. Hy-MT3 plain** was added, with the same packets, judge and two-order rule (`page_pack --set b`).

| shuf vs. plain | Meaning |
|---|---|
| About equal | Real context helps. |
| shuf loses | At least part of the ctx-vs-shuf gap is the cost of misleading context. |

## Reading the result

| Outcome | Meaning |
|---|---|
| ctx beats shuf | Real context improves page-level reading. |
| ctx beats plain and shuf beats plain about equally, ctx vs. shuf a tie | The page-level gain is again the prompt format. |
| Sugoi control not clearly lost | The judge is not sensitive, so the other results are uninformative. |
