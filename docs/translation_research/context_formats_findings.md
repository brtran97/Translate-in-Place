# Letting Hy-MT3 see its own earlier translations (dev, exploratory)

Goal: get more out of context in both quality modes. Earlier per-bubble formats (`hymt3_ctx`) give the
model the neighbouring Japanese only, so it never sees the English it has already written. These formats
fix that. Everything here is on the dev works (balloon_dream, boureisougi, rasetugari: 124 pages, 926
bubbles). Held-out is untouched.

## Formats (`scripts/translation/generate_context.py`)

Both walk each book in reading order, so every earlier bubble already has an English translation. Context
crosses page boundaries, as in `hymt3_ctx`. Decoding is the same as `hymt3_ctx` (greedy, repeat penalty 1.05).

- `hymt3_hist`: one request per bubble. The background holds the previous 4 bubbles as "Japanese => English
  already used", and the next 2 bubbles in Japanese.
- `hymt3_page`: one request per page. The whole page goes in as numbered lines, with the 4 bubbles before
  the page (and their English) as background. The model must answer with exactly one line per number.
  - If a line is missing or not English, that bubble alone is retried with the `hymt3_ctx` prompt.
  - This happened for 3 of 926 bubbles.
  - A bubble's internal line breaks are flattened, because they broke the numbering.

| | changed vs `hymt3_ctx` | invalid after retries | time on dev (RTX 4080 Laptop) |
|---|---:|---:|---:|
| `hymt3_hist` | 32% of bubbles | 2 | 149 s (sequential per book) |
| `hymt3_page` | 74% of bubbles | 2 | 96 s (1 request per page) |

## Blind page-level comparison against `hymt3_ctx`

The protocol is the same as in `page_eval_plan.md`: all dev pages, A/B in random order, both orders judged by
different Claude subagents. A win in one order and a tie or win in the other counts as a win; opposite wins
count as a tie.

| Comparison | pages | wins / losses / ties | clear wins / losses | p (sign) | order agreement | cross-bubble share of decisive |
|---|---:|---|---|---:|---:|---:|
| `hymt3_page` vs `hymt3_ctx` | 124 | **75 / 29** / 20 | 29 / 7 | < 0.0001 | 0.83 | 40% |
| `hymt3_hist` vs `hymt3_ctx` | 124 | 28 / 38 / 58 | 4 / 7 | 0.27 | 0.66 | 30% |

Raw labels: A 148, B 168, tie 136. The two orders cancel this position bias.

Table: `results/translation/research/tables/page_eval_dev.json`.

## What the judges said

- **`hymt3_page` wins** mostly on flow. Sentences split over several bubbles connect ("The wings of dreams /
  are hardened with wax"), and replies match what they answer. It also gets some readings and pronouns right
  that need the scene (仁 as Jin, 和音 as the name Kazune, "you" rather than "they" for the person addressed).
- **`hymt3_page` loses** on perspective and names within a page: "my sister" for the listener's sister,
  Tsubame for Suzume. Sometimes a line comes out garbled.
- **`hymt3_hist` barely changes anything**, and is not better. Showing earlier English pairs in the
  background is not enough: the model still translates each bubble on its own.

## Reading

The way to make Hy-MT3 use context is to have it **write the whole page at once**, not to give it more
background. Earlier, a sliding window of numbered lines that kept only the target line (`hymt3_doc`) was no
better per bubble. The difference here is that every bubble of the page comes from one coherent answer.

## Held-out confirmation: plan (frozen before the run, 2026-12-17)

- **Systems.** `hymt3_page` exactly as run on dev, with no change to prompt, k_prev or decoding.
  - Control: `hymt3_mix`. It uses the same numbered-page format, but every pseudo-page holds bubbles drawn at
    random from the whole book, with no background. So it has the format without the real content.
- **Data.** All 84 held-out pages (tencho_isoro, tojime_no_siora). Run once; no reruns.
- **Judging.** The same blind page-level protocol as above (`page_pack.py --set ho`, `page_tally.py --set ho`).
- **Comparisons**, all corrected together with Holm:
  1. `hymt3_page` vs `hymt3_ctx` (primary). It is confirmed if `hymt3_page` wins more pages and the sign test
     gives p < 0.05.
  2. `hymt3_page` vs `hymt3_mix`. This is the content effect: real page vs same format with random bubbles.
  3. `hymt3_mix` vs `hymt3_ctx`. This is the format effect alone.
- **Decision rule.** If (1) holds, `hymt3_page` replaces `hymt3_ctx` in `best` and becomes the teacher for
  re-distilling `fast`. If it does not, `best` keeps `hymt3_ctx`.

## Held-out confirmation: results

The run went as planned: one run, no changes. On held-out, 2 of 626 bubbles were invalid after retries in each of
`hymt3_page` and `hymt3_mix`. Table: `results/translation/research/tables/page_eval_ho.json`.

| Comparison (84 pages) | wins / losses / ties | clear wins / losses | p (sign) | Holm | order agreement | cross-bubble share of decisive |
|---|---|---|---:|---|---:|---:|
| 1. `hymt3_page` vs `hymt3_ctx` | **49 / 19** / 16 | 20 / 6 | 0.0004 | passes | 0.81 | 40% |
| 2. `hymt3_page` vs `hymt3_mix` | **50 / 21** / 13 | 21 / 4 | 0.0008 | passes | 0.78 | 38% |
| 3. `hymt3_mix` vs `hymt3_ctx` | 26 / 37 / 21 | 6 / 14 | 0.21 | fails | 0.80 | 30% |

Raw labels: A 167, B 200, tie 117.

- **Confirmed.** Translating the whole page beats the per-bubble context prompt on held-out (49 / 19). The margin
  is larger than real vs shuffled context in the earlier evaluation (35 / 17).
- **The gain is the content.** With the same numbered format but random bubbles, the result is no better than
  `hymt3_ctx`, and leans worse (26 / 37). The real page beats it 50 / 21. So the model uses what the page
  says, not just the list format.
- Following the decision rule, `best` now uses the page format (`format: page` in `configs/pipeline/final.yaml`),
  and `hymt3_page` is the teacher for re-distilling `fast`.

Caveats:
- The judge is an LLM (Claude subagents, blind, both orders), and no humans checked the judgments.
- This is a page-level preference test. The per-bubble acceptable rate of `hymt3_page` was not graded.
- The format was chosen on dev after two candidates (`hist`, `page`). Held-out was run once with the setup frozen.
