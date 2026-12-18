# Plan: using the page image as context

## Question

Whole-page translation (`hymt3_page`) is the current `best` mode. On held-out it beats per-bubble context 49 / 19
pages (`context_formats_findings.md`). The pages it still loses on are mostly errors the text cannot settle:
- who is speaking to whom (for example "my sister" for the listener's sister);
- the speaker's gender (he / she);
- names, and what "this" or "there" points at.

The drawing often settles these: the bubble's tail, the characters, what is in frame. The question is
whether the page image, turned into short facts about the scene, makes whole-page translation better.

## Design

Hy-MT3 stays the translator: 7B vision models translate Japanese worse than it does. A local vision model
only reads the page and writes notes that go into the `hymt3_page` prompt as background.

1. **Scene notes** (`scripts/translation/scene_notes.py`).
   - The model is Qwen3-VL-8B-Instruct (Q4_K_M, official GGUF), run by the same llama.cpp server build with
     `--mmproj`. It runs locally, so no dataset image leaves the machine.
   - Input:
     - the page image, with each bubble's box outlined and numbered in reading order (the dataset gives
       the boxes; in the pipeline they would come from the detector);
     - the same numbered Japanese lines.
   - Output: JSON with a one-sentence scene summary. For each bubble it also gives speaker (a short description, or the name if the
     page shows it), addressee, speaker gender, and what a deictic word points at, if any. "unknown" is allowed.
2. **Translation** (`generate_context.py --formats page_vis`).
   - This is `hymt3_page` with the notes added to the background as plain sentences.
   - Everything else is unchanged.
3. **Control** (`page_vis_shuf`).
   - It uses the same prompt, but the notes come from another page of the same book.
   - This separates real visual information from the effect of simply adding more text.

Hy-MT3 and the vision model do not fit on the 12 GB GPU together. Notes are generated in a first pass,
then translation runs in a second.

## Steps

1. Pilot, on dev only:
   - Write notes for about 5 dev pages and read them by hand.
   - Check that bubble numbers map to the right bubbles, that speakers are plausible, and that the JSON parses.
   - Fix the notes prompt here, not later.
2. Dev run (all 124 dev pages):
   - Generate `hymt3_page_vis` and `hymt3_page_vis_shuf`.
   - Judge blind at page level, with the same protocol as before, `page_pack.py` / `page_tally.py`:
     - `page_vis` vs `page`;
     - `page_vis` vs `page_vis_shuf`.
3. Held-out run (84 pages), only if dev shows a gain. The plan is frozen before the run:
   - Same systems and same comparisons, run once.
   - The primary test is `page_vis` vs `page`, with sign test p < 0.05; Holm correction is applied to both comparisons.

## What would count

- `page_vis` beats `page`.
- `page_vis` beats `page_vis_shuf`. Otherwise the gain is just extra prompt text, not the image.
- Cost: notes time per page, on top of the about 1.1 s per page for translation.

## Data rules

OpenMantra images (CC BY-NC) and Manga109 images (academic use only) are processed only by local models.
Notes stay under `results/translation/research/` (git-ignored); only aggregate tables are committed.

## Part 2: picture disambiguation and a chapter glossary

Part 1 (scene notes) gave no gain: the 8B model's speaker labels were near chance, and Hy-MT3 followed them
(image_context_findings.md). Part 2 drops speakers and asks only for things the model can see or read:

- **Glossary** (`scripts/translation/glossary.py`): one text-only request per chapter. The model reads all
  bubbles as "Japanese => draft English" (draft = `hymt3_page`) and lists names and recurring terms, each with one
  English form, plus gender and relationship only where the text makes them clear. Aim: the same name and term
  on every page. It reads the whole chapter, so a pipeline would need a pre-pass over the chapter.
- **Picture hints** (`scripts/translation/visual_hints.py`): per page, the numbered page image plus the numbered
  lines with the draft. The model describes what is drawn and adds a hint only for lines whose meaning the
  drawing settles (word sense, what これ/それ/あれ points at, an action, a sound effect). No speakers, pronouns
  or style.

Systems (`generate_context.py`): `page_g` = page + glossary; `page_gv` = page + glossary + picture hints.

Dev test (124 pages, page judging set `gv`): `page_gv` vs `page`, `page_gv` vs `page_g` (effect of the picture),
`page_g` vs `page` (effect of the glossary). Before translating, spot-check the glossary and a sample of
hints by hand. After judging, check every line that got a hint: did it change, and did it get closer to the
reference? Held-out only if dev shows a gain, with controls fixed in advance (another chapter's glossary,
another page's hints).
### Dev result and frozen held-out plan (written before the held-out run)

Dev (124 pages): `page_g` vs `page` 52/26/46 (p 0.004); `page_gv` vs `page_g` 28/34/62 (p 0.53); `page_gv` vs
`page` 58/25/41 (p 0.0004). The glossary helps; picture hints add nothing, so they are dropped.

Held-out (tencho_isoro, tojime_no_siora; 84 pages), run once, glossary prompt as on dev, no changes after:
- Glossaries made with `glossary.py` from the held-out `hymt3_page` drafts.
- Systems: `page_g`, and the control `page_g_other` (another book's glossary: the next book by name that has one,
  so tencho_isoro gets tojime_no_siora's and tojime_no_siora gets balloon_dream's).
- Page judging set `gho`: `page_g` vs `page` (primary) and `page_g` vs `page_g_other`. Sign test, Holm over
  the two. The glossary counts as confirmed only if both are significant.