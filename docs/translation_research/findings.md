# Translation research: findings

Branch `feature/translation-research`, 2026-12-08/09. Plan frozen in [preregistration.md](preregistration.md) before any held-out grade was seen.
All numbers below are acceptable rates (good + minor) from pooled blind grading; "fix/brk" are paired against the named baseline; CIs are page-clustered bootstrap 95% intervals of the acceptable-rate gap; p is the exact sign test on fixes vs breaks.

## Setup in one paragraph

Input is the human Japanese of OpenMantra (no OCR noise). Dev = 150 bubbles sampled from the three development works; held-out = the 316 frozen targets of the archived five-way comparison (two other works, 66 pages). Every distinct candidate string is graded once by a Claude subagent that sees the Japanese, the surrounding bubbles, both human references, and a shuffled, unlabelled list of candidates (`scripts/translation/judge_pack.py`, rubric in the judging folder). A second independent judge regraded a subset: dev 50 items, acceptable-vs-not agreement 0.975, Cohen kappa 0.942; held-out 75 items (263 strings), 0.981, kappa 0.937. Layout is a deterministic proxy (`length_fit.py`): the share of bubbles whose English would need a font below 12 px in the original text box.

## Held-out results (316 bubbles)

| System | acc% | fix / brk vs Sugoi | p | gap CI95 | <12 px |
|---|---|---|---|---|---|
| `sugoi` (MIT Sugoi V4, archived config) | 79.4 | | | | 13.6% |
| `hymt3_plain` (Hy-MT3-7B, bubble only) | 85.1 | 46 / 28 | 0.047 | [0.003, 0.111] | 16.1% |
| `hymt3_ctx` (Hy-MT3-7B, 4 prev + 2 next as background) | **88.0** | 49 / 22 | 0.002 | [0.030, 0.147] | 16.8% |
| `hymt3_shuf` (context from a random other page) | 87.3 | 48 / 23 | 0.004 | [0.032, 0.129] | 14.6% |
| `qwen3_ctx` (Qwen3-8B, same context) | 76.6 | 41 / 50 | 0.40 | [-0.094, 0.040] | 12.3% |
| `mbr_all_ctx` (COMET-MBR over sugoi, hymt3_ctx, qwen3_ctx) | 87.0 | 43 / 19 | 0.003 | [0.022, 0.133] | 13.6% |
| `fit_mbr_all_ctx` (same, among candidates that fit at >= 12 px) | 86.7 | 42 / 19 | 0.004 | [0.020, 0.127] | **5.1%** |
| `fit_hymt3ctx_else_sugoi` (not pre-registered) | 88.0 | 46 / 19 | 0.001 | [0.033, 0.137] | 9.5% |
| oracle over {sugoi, hymt3_ctx, qwen3_ctx} (ceiling) | 95.9 | | | | |

Dev (150) for comparison: sugoi 78.7, hymt3_plain 84.7, hymt3_ctx 88.0, hymt3_shuf 85.3, qwen3_ctx 74.7, fit_mbr_all_ctx 87.3 (11.3% <12 px vs Sugoi 18.7%). The held-out numbers reproduce dev almost point for point.

### Pre-registered hypotheses

- **H1 supported.** Hy-MT3 with context is acceptable more often than Sugoi: 88.0% vs 79.4%, CI excludes zero.
- **H2 not supported (as expected).** Context content barely matters: `hymt3_ctx` vs `hymt3_shuf` is 9 fixes / 7 breaks (p = 0.80). What helps is the background-style prompt itself: `hymt3_shuf` vs `hymt3_plain` is 14 / 7. Referent errors (the error type context should fix) are not reduced: 17 major referent errors with real context, 15 with shuffled context, 16 with none.
  - **Update (exploratory follow-ups):** this holds for per-bubble grading only.
    - In a blind page-level comparison of all 84 held-out pages, real context beats shuffled context: 35 / 17 pages, p = 0.018. Shuffled context also beats no context: 39 / 20. So at page level about half the gain is the prompt format and half is the content of the context, mostly consistent pronouns and speakers and replies that connect across bubbles. See `page_eval_findings.md`.
    - The 13% of bubbles that need context hold about a third of Hy-MT3's errors. See `context_subsets_findings.md`.
- **H3 supported.** `fit_mbr_all_ctx` is more acceptable than Sugoi (86.7%, CI [0.020, 0.127]) and needs a small font far less often (5.1% vs 13.6%).
- **H4 half supported:** the distilled Sugoi beats Sugoi (85.4%, CI [0.019, 0.099]), but its context does not matter. See the distillation section.

### Error types (held-out, major + invalid tags)

| System | sense | referent | omission | name | other |
|---|---|---|---|---|---|
| sugoi | 36 | 25 | 6 | 4 | 13 |
| hymt3_ctx | 21 | 17 | 0 | 3 | 3 |
| qwen3_ctx | 46 | 22 | 0 | 4 | 18 |

Hy-MT3's gain over Sugoi is mostly word sense and idiom (36 -> 21), then referents (25 -> 17), and it never produced romaji or empty output. The hardest bubbles (stuttered verbs, sentence fragments split across bubbles, a name read as a common noun: ビル as "building") defeat every system.

### Automatic metrics disagree with the grades

On dev, COMET ranked Sugoi (0.734) above Hy-MT3 with context (0.733) and plain Hy-MT3 (0.719), while blind grades put Hy-MT3 with context 9 points ahead. On held-out, COMET is a tie (0.757 vs 0.756). Do not use COMET or chrF alone to choose a manga translator; they were reported but not used for decisions.

## Exploratory dev-only results (not pre-registered)

| Variant | dev acc% | vs `hymt3_ctx` fix / brk | <12 px |
|---|---|---|---|
| `hymt3_ctx` | 88.0 | | 27.3% |
| `hymt3_doc`: translate the whole numbered scene, keep the target line | 89.3 | 12 / 10 (p = 0.83) | 30.7% |
| `hymt3_concise`: ctx prompt plus "keep it short for a small bubble" | 86.7 | 4 / 6 (p = 0.75) | 24.7% |
| `sugoi_ctx1`: zero-shot forced-prefix context with Sugoi | 75.3 | | |
| Qwen3-8B as a selector between candidates | 79-85 | | |
| JParaCrawl big | 52.7 | | |

The doc and concise rows come from a second judging wave (`dev150b`) that showed the judge only strings not graded before, so they were graded without the earlier candidates beside them. None of these beat the simple background prompt. The doc format sometimes misaligns lines (a name caption shifts the numbering). Asking for concision barely shortens Hy-MT3's output; picking among candidates by fit works much better.

## Distillation into Sugoi (H4)

Teacher: Hy-MT3 with the background prompt (4 previous + 2 next bubbles) on 29,966 Manga109 text boxes in approximate reading order (`distill_teacher.py`; 3 degenerate repetition outputs filtered). Student: Sugoi V4 converted to PyTorch (`sugoi_torch.py`, log-probs identical to CTranslate2), fine-tuned for 3 epochs (504 steps, about 13 minutes on an RTX 4080 Laptop GPU), and exported back to CTranslate2. It runs unchanged in MIT's Sugoi slot. Settings were frozen on dev in the preregistration addendum before any held-out student grade.

| System | dev acc% | held-out acc% | held-out fix / brk vs Sugoi | p | gap CI95 | held-out <12 px |
|---|---|---|---|---|---|---|
| `sugoi` | 78.7 | 79.4 | | | | 13.6% |
| `sugoift_ctx2` (2 previous bubbles in the source) | 84.0 | **85.4** | 32 / 13 | 0.007 | [0.019, 0.099] | 16.8% |
| `sugoift_ctx2_shuf` (same model, context from another page) | 80.7 | 84.8 | 32 / 15 | 0.019 | [0.012, 0.094] | 16.8% |
| `sugoift_noctx` (trained and run without context; exploratory) | 82.0 | 85.1 | 31 / 13 | 0.010 | [0.016, 0.099] | 15.2% |
| `hymt3_ctx` (teacher) | 88.0 | 88.0 | 49 / 22 | 0.002 | [0.030, 0.147] | 16.8% |

- **H4, first half, supported.** The student beats Sugoi on held-out by 6 points. That is about two thirds of the teacher's gain, at Sugoi's size and speed.
- **H4, second half, not supported.** Real vs shuffled context: 5 fixes / 3 breaks (p = 0.73). The student trained without any context is just as good (85.1%). The gain is distillation of the teacher's translation quality, not context use, which matches H2 for the teacher. The dev hint (6 / 1 for real context) did not replicate.
- Validation loss against the human OpenMantra references went up during distillation for the no-context student (2.87 -> 3.08). The student moves toward the teacher's wording and away from these references, while blind grades improve. Do not select a distilled model by reference loss.

## Recommendations for the pipeline

1. Replace Sugoi with Hy-MT3-7B (Q4_K_M, llama.cpp) plus the background prompt with the previous 4 and next 2 bubbles. On human-transcribed Japanese, that is about +9 points acceptable on both dev and held-out, with roughly half the sense errors.
2. Keep Sugoi as a second candidate and choose by fit: use the Hy-MT3 output when it fits the bubble at >= 12 px, otherwise Sugoi's, or run fit-aware COMET-MBR. This keeps most of the gain and cuts the share of tiny-font bubbles from 13.6% to 5-10%.
3. If a 7B model is too heavy for the pipeline, use the distilled Sugoi (`sugoift_noctx` or `sugoift_ctx2`; same architecture, drop-in CTranslate2 directory). It gives +6 points over Sugoi with no runtime change. The weights are local only (`models/sugoi_ft/`, not committed) and are reproducible with `distill_teacher.py` + `train_sugoi.py`.
4. Keep the page context.
   - Per bubble, it does not fix pronouns.
   - Across a page, it makes pronouns, speakers and set-ups consistent: in the page-level comparison, real context beats shuffled context (35 / 17 pages; `page_eval_findings.md`).
   - On the bubbles that need context, the 7B model often ignores information that is in the prompt (`context_subsets_findings.md`).
   - **Better: translate the whole page in one request** (`hymt3_page`). On held-out it beats the per-bubble context prompt 49 / 19 pages. The same format filled with random bubbles does not beat it, so the model is using the page content (`context_formats_findings.md`). Showing the earlier English per bubble (`hymt3_hist`) did not help.
5. Implemented: `configs/pipeline/final.yaml` offers `--quality fast` (distilled Sugoi) and `--quality best` (Hy-MT3, whole page per request, falling back to `fast`). `nllb` is kept as the proposal's baseline. See the README.
6. Caveats: one LLM family judged everything (mitigated by blinding and two judges with kappa ~0.94, not removed); the input is clean text, not OCR; the layout proxy is not MIT's renderer; Hy-MT3 is a 7B model served by llama.cpp, much heavier than the 276M-parameter Sugoi.
