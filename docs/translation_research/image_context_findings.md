# Page image as context: results (research only, not used in the pipeline)

Plan: `image_context_plan.md`. Everything here is on the dev works only (124 pages, 926 bubbles). Held-out is
untouched, because dev showed no gain.

## What was run

- **Scene notes.** Qwen3-VL-8B-Instruct (Q4_K_M, llama.cpp, local) read each page.
  - Each page had its translatable bubbles outlined and numbered. The model also got the numbered Japanese.
  - It wrote JSON: a scene sentence; characters (with description, gender and name); and per bubble the
    speaker, addressee, and what a pointing word refers to.
  - All 124 pages parsed, with no missing bubbles. It took about 9 s per page with 2 parallel requests,
    533 s in total.
- **`hymt3_page_vis`.** This is `hymt3_page` with the notes added as a "[Visual Notes]" block. The block says
  the notes are automatic and may be wrong.
- **`hymt3_page_vis_shuf`.** The control: the notes of a random other page of the same book.

The notes changed the translation of 500 of 926 bubbles, and the shuffled notes changed 393.

## Blind page-level comparison

The protocol is as before: both orders, different Claude subagents.
Table: `results/translation/research/tables/page_eval_vis_dev.json`.

| Comparison (124 dev pages) | wins / losses / ties | clear wins / losses | p (sign) | order agreement |
|---|---|---|---:|---:|
| `hymt3_page_vis` vs `hymt3_page` | 44 / 50 / 30 | 7 / 15 | 0.61 | 0.76 |
| `hymt3_page_vis` vs `hymt3_page_vis_shuf` | 41 / 48 / 35 | 14 / 16 | 0.53 | 0.82 |

## Reading

- **No gain.** With the notes, the result is a wash against whole-page translation without them, and it leans
  worse on clear margins (7 clear wins, 15 clear losses).
- **Real notes do not beat another page's notes.** So the translator is not getting usable information
  from the image this way.
- **The notes help where they are right.** On boureisougi/014, "the place where my older sister is" became
  "your sister", which matches the drawing. On boureisougi/029, "It was beautiful" became "You were beautiful".
- **The notes hurt where they are wrong.** The judges' reasons for `page` winning include new errors that follow
  wrong speaker or addressee notes. "I couldn't find you" and "looking for me" appear where the character is
  searching for an object, and there are lines shifted by one bubble. In the pilot, the vision model also put
  a line in the wrong character's mouth (boureisougi/023).
- **Bottom line.** An 8B vision model at Q4 reads manga speakers and bubble tails unreliably, and Hy-MT3 trusts
  the notes enough that wrong notes cost as much as right notes gain.

## Why there was no gain (analysis)

1. **The notes are close to chance on who is speaking.** I checked speakers by hand, from the dialogue and the
   reference translations, on 6 random dev pages (42 bubbles).
   - On the 5 pages that are conversations, 19 of 33 speaker labels are right (58%). These are mostly
     two-person scenes, where guessing gives 50%.
   - The one monologue page is right 9 / 9, which is easy.
   - Typical errors:
     - consecutive bubbles given to the same speaker even when the reply comes from the other person;
     - the same person listed twice as two characters with identical descriptions (boureisougi/031);
     - a speaker who relays someone else's words treated as the one quoted (boureisougi/021);
     - invented names.
   - When the speaker is wrong in a two-person scene, the addressee is wrong too.
2. **It never says "unknown".** It names a speaker for 95% of bubbles and an addressee for 82%. Only 3% are
   "unknown", so nothing filters out the wrong notes, despite the instruction to prefer "unknown".
3. **Hy-MT3 follows the notes, right or wrong.** The notes changed the pronouns (I/you/he/she...) in 112 bubbles.
   Measured against the human reference, 48 moved closer and 40 moved further, a net gain of only 8. The
   shuffled notes changed 85 bubbles: 30 closer and 33 further, which is chance. So the real notes carry only a
   weak signal, and it is mostly cancelled by their errors.
4. **It is not a format problem.** Output lines shifted by one bubble on only 1 page. Pages that `page_vis` won
   and pages it lost look alike: same number of bubbles and characters, and the same share of notes naming a
   speaker.
5. **The image helps only where the notes model is weakest.** Text-only whole-page translation already resolves
   most references. What is left needs the drawing: whose bubble a tail points to, or a speaker who is off panel.
   Reading those cues is exactly where the 8B vision model is unreliable.

## Possible next steps (not run)

- **Keep only the fields the model gets right more often.** These are the scene sentence and the characters'
  gender and names. Drop per-bubble speaker, addressee and reference, which caused the new errors.
- **Have the notes model abstain unless it is confident.** For example, ask for a confidence and keep only high ones.
- **A stronger vision model.** It does not fit in 12 GB next to Hy-MT3 at the same time; it would need the HPC
  or a second pass.

## Caveats

- Dev only, a single run of each system, and an LLM judge.
- The notes prompt was fixed after a 6-page pilot, with no tuning.

---

# Part 2: picture hints and a chapter glossary

Plan: `image_context_plan.md`, part 2. Tables: `results/translation/research/tables/page_eval_gv_dev.json`, `page_eval_gho.json`.

## What was run

- **Glossary** (`glossary.py`, Qwen3-VL-8B, text only, about 8 s per chapter): names and recurring terms with one
  English form each, plus gender and role. Prompt revised once after reading the first dev glossaries
  (use kana readings, skip the author credit and ordinary words), then frozen.
- **Picture hints** (`visual_hints.py`, about 3 s per page): what is drawn, plus a hint only for lines whose
  meaning the drawing settles.
- Systems: `hymt3_page_g` (page + glossary), `hymt3_page_gv` (page + glossary + hints), and on held-out
  the control `hymt3_page_g_other` (another book's glossary).

## Results (blind page judging, two orders combined)

| Set | Comparison | Wins / losses / ties | p |
|---|---|---|---|
| dev, 124 pages | page_g vs page | 52 / 26 / 46 | 0.004 |
| dev | page_gv vs page_g | 28 / 34 / 62 | 0.53 |
| dev | page_gv vs page | 58 / 25 / 41 | 0.0004 |
| held-out, 84 pages | page_g vs page | 28 / 24 / 32 | 0.68 |
| held-out | page_g vs page_g_other | 36 / 22 / 26 | 0.087 (Holm: n.s.) |

**Picture hints: no effect.** Of 926 dev bubbles the model flagged 16. Read by hand, none of them settles a
word sense; most just describe the panel ("the boy is pointing at the girl"). Only 5 of the 16 lines changed,
none clearly for the better. Hints were dropped after dev.

**Glossary: gain on dev, not confirmed on held-out.** By the frozen rule, the glossary is not adopted.

## Why the glossary helped on dev but not on held-out

- On dev, the page-at-a-time drafts spelled names differently across pages, and the glossary fixed that:
  Kureha 7 → 9 of 9 bubbles, Zaitou Hiroya 8 → 11 of 11, Kazune 2 → 3 of 3, Kagekagamaru 3 → 8 of 8.
- On held-out the drafts were already consistent (Mel 8 of 9, Store Manager 17 of 17). Only Raine changed
  (6 → 15 of 15). With little to fix, about 40% of lines still changed: the extra prompt text moves wording
  more or less at random.
- The glossary is only as good as the 8B model's reading of names. It cannot read rare kanji names, so it makes
  the draft's misreadings consistent (Zaitou for 在藤, which the reference reads Arifuji; Kagekagamaru for
  Kakyomaru). Every chapter's glossary listed the author credit (朽鷹みつき) as a character with an invented role,
  and some terms were coined ("Shimean").
- The dev win may also be partly due to tuning the prompt on dev once.

## Takeaway

A chapter glossary helps only where the drafts are inconsistent, and only to the extent that the names in it
are right. A pipeline could build it cheaply, but with this 8B model it is not a reliable gain. `best` stays
`hymt3_page`. Options for later (not run): a glossary from a stronger model or from the user, and adding the
glossary only when the drafts actually disagree on a name.