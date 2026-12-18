# Decision log

The choices we made on this project: what we decided, why, and where it shows up in the report. It's the first place to look when writing the Methods, Experiments, and Limitations sections.

- **What goes here:** any choice that changes what we measure or how we report it: data, splits, models, metrics, statistics, hardware, scope, and the alternatives we turned down. Pure code-structure choices don't go here; they stay in the PRs.
- **When to update:** whenever a task finishes (one PR or one plan), add the decisions it made. Also add any decision made in a meeting or a discussion with course staff the same day. If a later decision replaces an earlier one, don't delete the old entry: mark it **Superseded by** the new ID, so the report can explain what changed.
- **Who:** both partners. Each person logs the decisions in their own area (see Ownership, P2). Exp. 2's entries are ButterJZ's to write.
- **Relation to other files:** CLAUDE.md holds the current rules for working in the repo; `docs/architecture.md` holds the reference detail (code layout, data, models, setup); this file holds the history and the reasons. `docs/exp1_findings.md` holds observations (things we measured), not choices.

## Entry format

```
### AREA-N: short title
**Date:** YYYY-MM-DD · **Decided by:** who · **Source:** PR #, commit, or plan
**Decision:** what we chose.
**Why:** the reason, with numbers if there are any.
**Alternatives:** what we considered and turned down (optional).
**Report:** Methods | Experiments | Caveat | Limitation | Not reported, plus a note on wording if needed.
```

Areas: **P** project and scope · **D** datasets and splits · **S** synthetic dataset · **E1** Experiment 1 (text removal) · **E2** Experiment 2 (translation) · **PL** pipeline · **I** infrastructure and reproducibility. Numbers only go up within an area. A decision made before this log existed carries the date it was originally made.

## Index of report caveats

Everything below marked **Report: Caveat** or **Limitation**, in one place:

| ID | Caveat |
|---|---|
| E1-3 | The community manga LaMa (C2) has undocumented training data that may include Manga109 or OpenMantra. |
| S-9 | Art background labels come from a rule-based classifier (66/74 = 89% agreement with hand labels). |
| S-8, E1-15 | Only 296 test crops (dark_fill n=38): a 512 window clear of text exists on only 391 of 1,093 test pages. Paired intervals still resolve differences of about 0.01 LPIPS on dark fill (E1-15). |
| E1-9 | Bootstrap intervals resample pages; crops from the same title remain correlated (11 test titles). No multiple-comparison correction. |
| D-4 | comic-text-detector was trained partly on Manga109-s, so detection on Manga109 pages may look better than on unseen manga. |
| E1-11 | The residual-text score reuses the same detector, so it can only find text-like residue; the hand-check (E1-25) found readable leftovers rare but visible artifacts common. |
| E1-6 | Development numbers from the ONNX 24-crop baselines (PR #8) are not reported results. |
| PL-4 | Sound effects drawn into the art are out of scope. |
| E1-16 | Background count: "white" includes text on plain paper, not only in bubbles (not the same as the synthetic white_bubble). OpenMantra regions come from the detector (1.8% of bubbles had no block). 3.4% (Manga109) / 13.6% (OpenMantra) of regions are too small to label. |
| E1-18 | Background hand-check: one labeler, predicted label visible; 79/97 (81%) agreement on real text regions, line_art only 8/25. |
| E1-20 | Corrected background shares lean toward the raw ones (labels visible). With 25 tiles per label, the white interval can't include the white label's own precision: white is at least ~84–85% (Wilson floor), and dark_fill has no interval. |
| E1-21 | Residual-text score: manga-ocr invents text in partial crops (counts capped at each region's input count). OpenMantra has no SFX annotations, so its sound effects are scored like text. The score measures whether text goes away, not fill quality. |
| E1-24 | Real pages: paired page bootstrap per dataset; pages within a title are correlated; art-type rows on fewer than ~12 pages have no interval. |
| E1-25 | Real-page hand-check: one labeler, not paired across methods. Readable leftover text was rare (1 of 223 tiles), so the score's recall on readable text can't be estimated; `m` mixes text fragments and fill artifacts, and the score flags 24% of `m`/`t` tiles. |
| E1-26 | Qualitative figures show cases selected by score (rule stated in each caption), not typical outputs. |
| E1-28 | No fill-quality measure on real pages: the residual score can't see smooth wrong fills (Telea), so Telea's low score isn't read as cleaner than big-lama. H3's real-page test: E1-37. |
| E1-38, E1-39 | 9,000 steps is ~9.7 epochs, just below the planned 10–15. The 9,000-step final was evaluated (2026-12-11), so the pre-registered 4,000-step fallback wasn't used; 4,000 is reported as an intermediate budget. |
| E1-37, E1-49 | H3 on real pages uses the residual score on the pixel and box masks; a low box score only rules out text-like marks (Telea scores low with smears). The optional human rating wasn't done (E1-49), so real-page fill quality is shown only qualitatively. |
| E1-48 | C5 (text-mask fine-tuning of the community model) wasn't run: whether it helps a model already adapted to manga is untested. |
| E1-40 | Stage 2 settings weren't swept: upstream-derived defaults (fp32, D BatchNorm in train mode), learning rate chosen between two values on 2k-step C3 pilots (val only), fixed step budget with the final export evaluated; tuned on C3, reused for C4. |
| E1-53 | The C3/C4 vs. community-model comparison was added after the main results were known (secondary, post hoc). |
| E1-54 | Telea's dark-fill lead split by flatness: the split was chosen after the outputs were seen (post hoc). |
| P5 | Each stage was evaluated in isolation; how detection and OCR errors propagate through the full pipeline was not measured. |
| I-4 | Stage 2 GPU training isn't bit-exact (cuDNN nondeterminism); the data order and masks are seeded and identical for C3 and C4. |
| E2-3, E2-9 | Translation quality is judged by an LLM (blind, both A/B orders), not by people. |
| E2-8 | Context-need subsets are post hoc on an already graded held-out set (exploratory). |
| E2-10 | Whole-page translation was chosen on dev and confirmed once on 84 held-out pages from 2 works. |
| E2-11, E2-12 | Image context was tested with one local 8B vision model only; a stronger model is untested. |

---

## P: Project and scope

### P1: Two controlled experiments are the research contribution
**Date:** 2026-11-09 · **Decided by:** both · **Source:** CLAUDE.md
**Decision:** Most pipeline stages use pretrained models as is. The research value comes from two experiments: text removal (Exp. 1) and context-aware translation (Exp. 2). If time runs short, cut in this order: typesetting stretch goal, LoRA fine-tuning, FID, human evaluation.
**Why:** a 5-week, 2-person project can't train every stage; controlled comparisons give a defensible result.
**Report:** Methods (scope paragraph).

### P2: Ownership
**Date:** 2026-12-03 · **Decided by:** both · **Source:** CLAUDE.md (8d80bfe)
**Decision:** brtran97 owns text removal (Exp. 1) and the synthetic dataset generator. ButterJZ owns translation (Exp. 2) and its design choices. How far each experiment goes is decided as results come in, not by a fixed cut-off.
**Report:** Not reported (contribution statement, if the course asks for one).

### P3: Exp. 2 is documented in ButterJZ's docs; CLAUDE.md and architecture.md point there
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** PR #31 merge, plan `2026-12-17-partner-translation-pr.md` (local)
**Decision:** after PR #31, CLAUDE.md's "Core experiment 2" section no longer restates the design. It points to the E2 and PL-0 entries here, to `docs/translation_research/` and to the README's "Translation quality modes". The original plan (NLLB/mBART with k = 0/2/4 previous bubbles, scored by BLEU/chrF/COMET) is out of date: ButterJZ's blind pooled LLM grading (E2-3) and later entries are the current design. `docs/architecture.md` stays scoped to Exp. 1, the synthetic dataset and the shared pipeline, and points to his docs for Exp. 2.
**Why:** Exp. 2's design is ButterJZ's (P2), and two copies of it would drift apart. architecture.md was written for the text-removal side.
**Report:** Not reported.

### P4: Report format and structure
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** Exp. 1 write-up plan `2026-12-17-exp1-writeup.md` (local)
**Decision:**
- NeurIPS single-column template with no page limit. This replaces the "6–8 pages, IEEE/NeurIPS" first planned (CLAUDE.md, Milestones).
- Exp. 1's section:
  - a short related-work paragraph;
  - Method with a **Metrics** paragraph: each metric's full name, what it measures and which direction is better, without formulas;
  - Results as run-in paragraphs per hypothesis, each difference with its 95% paired interval;
  - Limitations framed as what the comparison shows.
- Appendix sections, not a list: full synthetic tables, the background count, fine-tuning details, the secondary C2 comparison.
- Each partner writes an "Individual reflections" section. There is no member-contributions section built from the commit history.

**Why:** the course's example report from the same term uses this layout. The example reports explain metrics at this level, and the course sets no page limit.
**Report:** Not reported (it is the report's layout).

### P5: Scope at submission: stages evaluated in isolation; Gradio demo is future work
**Date:** 2026-12-18 · **Decided by:** brtran97 · **Source:** discussion during the Exp. 1 write-up
**Decision:**
- **No stage-by-stage error attribution across the whole pipeline.** Each experiment isolates its own stage. Exp. 1 compares inpainters on the same masks: exact synthetic masks, or one fixed detector, with the same detector and OCR scoring every method on real pages. Exp. 2 is evaluated apart from detection and inpainting (E2 entries).
- **The Gradio demo** planned for week 4 is not part of the submission. It is listed as future work.
- **The 20-minute presentation** has been given.

**Why:** the experiments were split so that errors from detection and OCR don't enter either comparison. An end-to-end attribution would measure a different question, and the time goes to the report.
**Report:** Limitation: "each stage was evaluated in isolation; how detection and OCR errors propagate through the full pipeline was not measured". Future work: the interactive demo.

### P6: Public release: Apache-2.0, history kept, docs public as they are
**Date:** 2026-12-18 · **Decided by:** both (brtran97; ButterJZ agreed to every point) · **Source:** plan `2026-12-18-public-release.md` (local), PR #34, PR #35, `docs/public_release.md`
**Decision:**
- **License:** Apache-2.0 for the code and docs (`LICENSE`), with a `NOTICE` that credits the LaMa code adapted in `lama_train/losses.py` and `masks.py` and lists what the license doesn't cover (`docs/img/`, quoted dialogue).
- **Git history kept as it is:** no rewrite. Commit author emails stay visible.
- **All docs go public as they are,** ButterJZ's planning notes and analysis docs in Chinese included.
- **No report link** for now: the report was written for the course.
- **README image:** one OpenMantra page run through the pipeline (`docs/img/example_sheet.jpg`, rasetugari p.003, CC BY-NC 4.0, credited). It is the one exception to "never commit OpenMantra images". Nothing derived from Manga109 is shown, synthetic crops included.

**Why:**
- The ported files are Apache-2.0 already, and Apache-2.0 is compatible with GPL-3.0. GPL-3.0 is the license of comic-text-detector and manga-image-translator, which are cloned at run time and never included.
- The full scrub (I-7) found nothing to remove.
- A rewrite would change every commit id: those recorded in results and in the C3/C4 exports (e.g. `e05c609`) would no longer exist publicly. GitHub would also keep the old commits under `refs/pull/*`.
- CC BY-NC 4.0 allows non-commercial sharing and adaptation with credit.

**Alternatives:** MIT (the ported files would still need Apache notices); GPL-3.0 (the safest match for the run-time imports, but it restricts reuse); rewriting the history to noreply addresses (rejected for the reasons above).
**Report:** Not reported (code availability).

---

## D: Datasets and splits

### D-1: Manga109 is the source of real pages and synthetic data
**Date:** 2026-11-09 · **Decided by:** both · **Source:** CLAUDE.md
**Decision:** Use Manga109 (release `Manga109_released_2026_05_21`, 109 titles, 10,602 usable pages) under its academic license. Never commit its images; release the generator, configs, and seeds instead. Every page shown in the report gets "courtesy of [Author]" and a Manga109 citation.
**Report:** Methods (data), plus figure credits.

### D-2: Split by manga title, never by patch
**Date:** 2026-11-09 · **Decided by:** both · **Source:** CLAUDE.md, `configs/data/manga109.yaml`
**Decision:** Train / val / test = 80 / 10 / 10% of titles, seed 0 (`split_books` sorts before shuffling, so the split doesn't depend on input order). The test split has 11 titles and 1,093 pages.
**Why:** patches from one title share artist and style; splitting by patch would leak them across splits.
**Report:** Methods.

### D-3: OpenMantra for evaluation only
**Date:** 2026-11-09 · **Decided by:** both · **Source:** CLAUDE.md
**Decision:** OpenMantra (5 series, 214 pages, 1,592 bubbles in reading order, CC BY-NC 4.0) is used only for evaluation: translation references for Exp. 2, and real pages for Exp. 1's residual-text score.
**Why:** it's small, and it's the only parallel ja-en manga set with reading order.
**Report:** Methods. Cite Hinami et al., AAAI 2021.

### D-4: comic-text-detector and manga-ocr used as is
**Date:** 2026-11-09 · **Decided by:** both · **Source:** plan `2026-11-09-run-pipeline.md`
**Decision:** Detection and OCR are pretrained and never fine-tuned.
**Why:** not part of either research question.
**Report:** Caveat: the detector was trained partly on Manga109-s.

---

## S: Synthetic text-removal dataset

### S-1: Synthetic pairs built from text-free Manga109 crops
**Date:** 2026-11-18 · **Decided by:** brtran97 · **Source:** CLAUDE.md, plan `2026-12-04-synth-generator.md`
**Decision:** Take crops with no text in them, render Japanese text onto them, and use the untouched crop as the ground truth. This gives exact targets, which real pages can't.
**Report:** Methods (our contribution).

### S-2: Native 512×512 crops
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:** Crops are 512×512 at native resolution: never resized, and never across the spine of a two-page spread. They stay clear of text boxes plus a 16 px margin and of the sound-effect polygons from the COO annotations.
**Why:** resizing destroys screentone. 512 matches the community LaMa's training size and stage 2 training, and it gives bubbles their surrounding context.
**Report:** Methods.

### S-3: One text block per sample; Noto CJK fonts; hand-written vertical layout
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:**
- One block per sample: vertical (~85%) or horizontal (~15%), 20–48 px characters.
- The text comes from the same split's Manga109 transcriptions.
- Fonts: Noto Serif / Sans CJK JP, Regular and Bold, pinned by SHA-256.
- Vertical layout is placed character by character, with vertical punctuation forms, rotated long marks, and simple line-break rules.

**Why:** Pillow here has no vertical-text support (raqm), and open-licensed fonts can be redistributed.
**Report:** Methods (one or two sentences), with credit to the partner's `scripts/add_text.py` approach.

### S-4: Text styles
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:**
- In bubbles: black text.
- On art: black with a 2–5 px white outline (~60%), plain black (~20%), or white with a black outline (~20%). Plain black is never used on dark fill.
- About 25% of art samples are rotated up to ±8°.

**Report:** Methods (sample appearance).

### S-5: Drawn empty bubbles for the white-bubble type
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:**
- Draw an empty bubble (a wobbly ellipse, or a rounded-rectangle narration box, with a tail on about half) into the target, then render the text inside it.
- The bubble's interior polygon is saved, for stage 2's random-mask sampler.

**Why:** almost every real Manga109 bubble contains text, so text-free crops almost never include an empty bubble.
**Report:** Methods. Limitation: synthetic bubbles are more regular than hand-drawn ones.

### S-6: Pixel mask and box mask per sample
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:**
- `mask_pixel` is the rendered text including its outline, undilated.
- `mask_box` is one axis-aligned box around it, padded 4 px.

**Report:** Methods (inference masks).

### S-7: Degrade the text only
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14, CLAUDE.md
**Decision:**
1. Blur the text layer (σ 0.3–1.0) and give the input one JPEG pass (quality 70–95).
2. Paste the original back into every 8×8 block the text doesn't touch, and everywhere outside the evaluation region.

The target is the untouched scan, so the input equals the target outside the evaluation region. Whole-image degradation is only an optional stage 2 training augmentation.
**Why:** real text has soft edges and JPEG artifacts, but degrading the whole image would change the target too and blur the comparison.
**Alternatives:** whole-image degradation (rejected for the test set).
**Report:** Methods.

### S-8: Test split takes every usable window
**Date:** 2026-12-05 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:**
- Take every usable crop window in the test titles, capped at 150 per type and 2 per page.
- Never relax the filters to fill a type.
- Result: 296 samples (white_bubble 92, screentone 64, line_art 102, dark_fill 38), seed 0, commit d12fce5.

**Why:** only 391 of 1,093 test pages have a 512 window clear of text, and the detector rejects about half of those windows (731 in total). Dark areas carry more unannotated text.
**Alternatives:** smaller native crops to get more samples (kept in reserve; see E1-9).
**Report:** Methods (sample counts). Caveat: small per-type n.

### S-9: Rule-based background classifier
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14, CLAUDE.md
**Decision:**
- Four types (white, screentone, line_art, dark_fill), assigned by hand-tuned rules on grayscale images, shared by the generator and the real-page background count.
- white_bubble is exact by construction (the bubble is drawn); the other three come from the classifier.

**Why:** there are no background labels in Manga109, and a rule is reproducible.
**Report:** Caveat: 66/74 (89%) agreement with hand labels; 26 more of the 100 checked regions were too ambiguous to label, and the hand labels were made with the predicted label visible. Call the groups "background type as assigned by our classifier", and don't read small differences between art types as significant. User spot-check of the test split accepted the arguable screentone/dark_fill and screentone/line_art cases (2026-12-05).

### S-10: Crop filters
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:** Reject a crop if:
- comic-text-detector finds a box or at least 300 px of its raw text mask (to catch unannotated text)
- it has less than 3% ink, or it contains colour
- an art placement falls across a panel frame edge, or its quadrants disagree on the background type

**Report:** Methods (one sentence).

### S-11: Reproducible from config and seed
**Date:** 2026-12-04 · **Decided by:** brtran97 · **Source:** PR #14
**Decision:**
- Everything comes from `configs/data/synth_<split>.yaml` plus a seed.
- Each title gets its own random generator, seeded from (seed, split, title).
- The run writes its config, font hashes, and commit next to the samples.

**Report:** Methods / reproducibility statement.

### S-12: Train and val splits for stage 2: every usable window, 3 text variants on train
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-train-split.md`, PR #22
**Decision:**
- **Train** (87 titles): the test split's generator, filters and text settings, but no per-type cap (every usable 512 window) and **3 text renderings per window** (`variants_per_window: 3`). A window's variants share the crop and background type; their text, font, size, position and style differ. Bubble variants each get their own drawn bubble.
- **Val** (11 titles): built exactly like the test split (one rendering per window). Used for training curves and the debug fine-tune's choices only, never reported.
- Quotas, `made_windows` and the shortfall count windows; `made` counts samples. With one variant the generator writes no `variant` key or column, and the test split regenerates byte for byte (checked 2026-12-09: 1,482 files identical to d12fce5's).
- Result (2026-12-09, Mac CPU, 7fe52a9, seed 0):
  - train: 2,493 windows → **7,404 samples** (white_bubble 735 / 2,205, screentone 568 / 1,654, line_art 779 / 2,333, dark_fill 411 / 1,212; windows / samples). 75 extra variants found no placement (not retried). The detector rejected 4,217 windows. 37 min, 4.0 GB. The shortfall in its `config.yaml` is against the no-cap totals and means nothing.
  - val: **352 samples** (108 / 88 / 109 / 47), 4.3 min.

**Why:** a 512 window clear of text is rare (on the test titles, only ~36% of pages have one), so the 87 train titles give 2,493 crops. Three renderings per crop add text variety for C4 without more crops. C3 sees the same crops (each variant's clean target, with fresh random masks), so the crop set stays identical for C3 and C4.
**Alternatives:** one rendering per crop (~2.3k samples; regenerate if the debug fine-tune overfits); 256 px native crops (many more windows, 4x cheaper steps, but text blocks capped at ~150 px, it supersedes S-2's 512 crops, and the train resolution would differ from the 512 test crops).
**Report:** Methods (training data: crops, variants, val split). **Methods note:** the type mix follows the census (art-heavy: 71% of train windows are art types, white_bubble 29%), not the real-page distribution (~97% of real text on white after correction, E1-20); it is identical for C3 and C4.

---

## E1: Experiment 1, text removal

### E1-1: Conditions
**Date:** 2026-11-18 (C2 added), 2026-12-03 (staged) · **Decided by:** brtran97 · **Source:** plan `2026-11-18-exp1-text-removal.md`
**Decision:**
- C0: OpenCV Telea (radius 3)
- C1: big-lama, zero-shot
- C2: community manga LaMa, zero-shot
- C3: big-lama fine-tuned on our crops with random masks
- C4: the same with text-shaped masks
- C5 (optional): the community model fine-tuned with text masks

**Why:** C3 vs. C4 isolates the mask shape (the main claim). C2 is the existing manga fine-tune that nobody has evaluated quantitatively.
**Report:** Methods / Experiments.

### E1-2: Two stages, both run
**Date:** 2026-12-03 · **Decided by:** both · **Source:** CLAUDE.md (8d80bfe)
**Decision:** Stage 1 runs the zero-shot conditions C0–C2 plus a count of background types. Stage 2 runs fine-tuning (C3/C4). Both stages run whatever stage 1 shows; stage 1 only shapes how stage 2 is analysed.
**Report:** Experiments.

### E1-3: Only hash-verified checkpoints
**Date:** 2026-12-03 · **Decided by:** both · **Source:** PR #13, CLAUDE.md
**Decision:**
- Every LaMa checkpoint is pinned by SHA-256 in its config and refused if the file differs. The hash goes into every run's record.
- C2 uses Sanster's TorchScript re-host of dreMaz's model. All three published formats were verified bit-identical (989 tensors).

**Report:** Methods. Caveat (C2/C5): training data undocumented, may include Manga109 or OpenMantra.

### E1-4: Fine-tuning starts from big-lama, not the community model
**Date:** 2026-11-18 · **Decided by:** brtran97 · **Source:** plan `2026-11-18-exp1-text-removal.md`
**Decision:** C3/C4 start from big-lama. C5 covers the community model as an optional add-on.
**Why:**
- big-lama never saw manga, so our split by title holds.
- C3 vs. C1 cleanly answers "does manga training help?".
- The community model's training setup is unknown.

**Report:** Methods.

### E1-5: Metrics inside a fixed evaluation region E
**Date:** 2026-12-03 · **Decided by:** brtran97 · **Source:** PR #12, CLAUDE.md
**Decision:**
- E = box mask ∪ pixel mask dilated 5 px: one region per sample, shared by every method and inference mask.
- MAE/PSNR are computed on the pixels in E.
- SSIM over E plus a 5 px ring.
- LPIPS (AlexNet) on a padded box around E, at least 64×64.

**Why:** every method copies the original pixels back outside its mask, so full-crop scores would dilute the differences and mix in mask size. A fixed E keeps the mask ablation paired, and leftover text counts as error.
**Report:** Methods (say explicitly that the metrics are computed inside the mask).

### E1-6: ONNX development baselines are not reported
**Date:** 2026-12-03 · **Decided by:** both · **Source:** CLAUDE.md
**Decision:** The partner's local ONNX 24-crop numbers (PR #8) are development notes, not results.
**Why:** the ONNX exports aren't verified against the pinned weights and run on a fixed padded canvas.
**Report:** Not reported (or a one-line mention as development work).

### E1-7: Group PSNR from the mean MSE
**Date:** 2026-12-03 · **Decided by:** brtran97 · **Source:** PR #12 review
**Decision:** A group's PSNR is computed from its mean squared error, not by averaging per-sample PSNR.
**Why:** exact fills (MSE 0) have no per-sample PSNR. Averaging would drop the best samples and break the pairing between conditions.
**Alternatives:** dropping exact fills (the original plan; rejected).
**Report:** Methods: "PSNR computed from the mean squared error over the group's samples".

### E1-8: White-fill reference row
**Date:** 2026-12-03 (decided), 2026-12-05 (built) · **Decided by:** brtran97 · **Source:** PR #15
**Decision:** Add "paint the hole white" as a reference row on the synthetic test set. It isn't a hypothesis condition.
**Why:** on fake screentone it beat Telea on MAE in 44/45 cases while SSIM favoured Telea in 36/45 (`docs/exp1_findings.md`). Measuring it on the real test set shows why we report several metrics and break them down by background type.
**Outcome (2026-12-08):** on the real test split the fake-data result reversed: Telea beats white fill on screentone in 62–63 of 64 crops. The row stays: white fill is near-exact on white bubbles and the worst method on dark fill, which still argues for the per-background breakdown.
**Report:** Experiments (results table, marked as reference).

### E1-9: Paired bootstrap, resampling pages
**Date:** 2026-12-05 · **Decided by:** brtran97 · **Source:** PR #15
**Decision:**
- 10,000 replicates, 95% percentile intervals, seed 0.
- The unit is the Manga109 page: a page's crops are drawn together, within each background type.
- Every condition and inference mask uses the same draws (paired), and PSNR comes from each replicate's mean MSE.
- A group drawn from a single page gets no interval.

**Why:** a page gives up to 2 crops, which are correlated. With only 11 titles, resampling titles would give unstable intervals.
**Alternatives:** single crops (too narrow), titles (too few).
**Report:** Methods. Caveat: crops from the same title stay correlated; no multiple-comparison correction.

### E1-10: FID deferred
**Date:** 2026-12-05 · **Decided by:** brtran97 · **Source:** PR #15
**Decision:** No FID in stage 1. Output images are saved, so it can be computed later without rerunning anything.
**Why:** FID needs thousands of images to be stable. We have 296 crops (38 for dark_fill), and per-type FID is meaningless at this size.
**Report:** Limitation, if FID stays out.

### E1-11: Real-page set and residual-text score
**Date:** 2026-12-03 · **Decided by:** brtran97 · **Source:** CLAUDE.md
**Decision:**
- Real pages: all 214 OpenMantra pages, plus 10 seeded pages per Manga109 test title (110 pages).
- Metric: run OCR on the inpainted output and count the leftover characters.
- The bootstrap unit is the page.
- About 20 pages get hand-checked for undercounting.

**Report:** Methods. Caveat: the score reuses the detector, so it likely undercounts leftover text; pages within a title are correlated.

### E1-12: Inference-mask ablation
**Date:** 2026-11-18 · **Decided by:** brtran97 · **Source:** plan `2026-11-18-exp1-text-removal.md`
**Decision:** Every condition runs with three inference masks: pixel, pixel dilated 5 px, and box (hypothesis H4). C4 trains on pixel masks only, with random dilation (proposed; stage 2).
**Why:** training C4 on boxes would make it nearly identical to C3.
**Report:** Experiments.

### E1-13: One GPU type for all conditions
**Date:** 2026-12-05 · **Decided by:** brtran97 · **Source:** PR #15, CLAUDE.md conventions
**Decision:** All conditions run back to back in one Slurm job on `courses-gpu`, so they share one GPU. The comparison script refuses runs from different devices or GPUs.
**Why:** results differ slightly across hardware (Mac vs. Explorer boxes shifted by 1–3 px in the demo).
**Report:** Methods (hardware line).

### E1-14: Exp. 1 evaluation pinned to P100; training GPU decided separately
**Date:** 2026-12-08 · **Decided by:** brtran97 · **Source:** conversation 2026-12-08, `submit.sh --gpu p100`
**Decision:** Every Exp. 1 evaluation run (stage 1 C0–C2 and white fill, and later the stage 2 C3/C4/C5 evaluations) runs on a P100 in `courses-gpu`. The GPU for stage 2 *training* is chosen separately after the debug fine-tune measures memory and speed; C3 and C4 must train on the same type, which doesn't have to match the evaluation GPU.
**Why:** `courses-gpu` assigns any free GPU unless one is requested, and its two types differ. Stage 2 results must be compared with stage 1 on the same GPU type (E1-13). P100s are the most available (~38 vs. 8 V100s in `courses-gpu`, several idle on 2026-12-08), and evaluation takes minutes, so the slower GPU costs little.
**Alternatives:** V100-SXM2 for evaluation too (one hardware line for all of Exp. 1, but only 8 GPUs to compete for); no pin (stage 2 might land on another type and force a stage 1 rerun).
**Report:** Methods (hardware line: "all evaluations on an NVIDIA P100"; training GPU stated separately).

### E1-15: Keep the 296-crop test split; dark_fill stays at n=38
**Date:** 2026-12-08 · **Decided by:** brtran97 · **Source:** stage 1 results (`results/inpainting/stage1_synth/`), conversation 2026-12-08
**Decision:** No more test crops for stage 1. The split stays at 296 (dark_fill 38).
**Why:** comparisons are paired, and two models' per-crop scores correlate strongly (r = 0.95 for C1 vs. C2 LPIPS on dark fill), so difference intervals are narrow: C2 − C1 LPIPS on dark fill has width 0.017 (unpaired: ~0.076), similar to screentone's 0.021 with 64 crops. Non-significant dark-fill differences are therefore near zero, not unresolved.
**Alternatives:** generate more crops from smaller native windows. Revisit if a stage 2 difference on dark fill is below ~0.01 LPIPS.
**Report:** Methods (sample sizes) and Caveat (S-8): say that intervals are paired and give their widths.

### E1-16: Background count: regions and the pixels classified
**Date:** 2026-12-08 · **Decided by:** brtran97 · **Source:** plan `2026-12-08-background-count.md`, branch `feature/background-count`
**Decision:**
- **Manga109:** one region per annotated text box, with no margin.
- **OpenMantra:** its boxes cover the whole bubble, so a bubble's region is the union of the comic-text-detector blocks whose centre lies inside the bubble box, clipped to it. A bubble with no such block is `undetected`.
- **Pixels classified:** the region minus the detector's refined text mask **dilated 3 px**, minus the other regions' boxes, minus the COO sound-effect polygons. Under 256 pixels left → `too_small`.
- The classifier is the one from S-9, unchanged.

**Why:**
- The full OpenMantra box includes the bubble outline and the art at its corners, which would push white bubbles toward line_art.
- The dilation was 5 px (the pipeline / E value) in the plan. On the debug pages it left 15% of Manga109 and 34% of OpenMantra regions `too_small`, mostly short bubble text, which biases white down. 3 px kept the art labels identical (40-page check) and cut `too_small` to 3.4%.

**Alternatives:**
- Classifying the full OpenMantra box (rejected, see Why).
- A ring around the box instead of its inside (rejected: the ring reaches bubble outlines, and line_art rose to 26–53% on pages that are nearly all bubbles).
- A 3 or 8 px margin (more line_art for the same reason; 3 px kept as a sensitivity run, with dilation 5).

**Report:** Methods (one paragraph). Caveat: see the index.

### E1-17: Background count scope and outputs
**Date:** 2026-12-08 · **Decided by:** brtran97 · **Source:** plan `2026-12-08-background-count.md`
**Decision:**
- Every page of the Manga109 test split (15,878 boxes) and of OpenMantra (1,592 bubbles), not only the 110-page real-page set. The per-region CSV allows that subset later.
- Run on the Mac CPU, with the device logged. E1-14's P100 rule covers inpainting comparisons, not this.
- `per_region.csv` holds ids, labels and features, but no coordinates (Manga109 box coordinates would reproduce the annotations). Detector output is cached under `data/cache/` (gitignored).

**Report:** Methods (data line).

### E1-18: Hand-check of the background count
**Date:** 2026-12-08 (design), 2026-12-09 (labels) · **Decided by:** brtran97 · **Source:** conversation 2026-12-08, `results/inpainting/background_count/hand_labels.csv`
**Decision:**
- 100 regions, 25 per predicted label, half per dataset where possible (OpenMantra has only 2 dark_fill regions, so Manga109 supplied 23), drawn at random with seed 0.
- Pages shown on the debug overlays were excluded from the sample.
- Labeled by one person (brtran97) **with the predicted label visible**, as in the train check (S-9). `x` = unclear, including a box that covers more than one bubble.

**Why:** the user chose to label as in the train check. A blind sheet was tried, but its CSV still listed the prediction, so it wasn't blind. A second labeler was considered and skipped.
**Outcome:**
- 79/97 agree (81%), 3 unclear. Manga109 49/61, OpenMantra 30/36.
- Per predicted label: white 25/25, screentone 22/23, dark_fill 24/24, line_art 8/25. 14 of the line_art tiles were white: leftover strokes of undetected text, or bubble outlines.
- line_art differs by dataset: 1/13 right on Manga109 (11 really white), 7/12 on OpenMantra (Fisher p = 0.005 for white).

**Alternatives:** a blind check (abandoned, see Why); a second labeler on 30 tiles for inter-rater agreement (skipped).
**Report:** Methods (hand-check). Caveat: one labeler, prediction visible, so the agreement may be overstated.

### E1-19: No retuning of the background classifier on test titles
**Date:** 2026-12-08 · **Decided by:** brtran97 · **Source:** plan `2026-12-08-background-count.md`
**Decision:** the classifier thresholds stay as tuned on train regions (S-9). The lower agreement on real text regions (E1-18) is reported and corrected for (E1-20), not tuned away.
**Why:** tuning on test titles after seeing their labels would make the agreement figure meaningless.
**Report:** Methods (one sentence).

### E1-20: Background distribution reported raw and corrected
**Date:** 2026-12-08, revised 2026-12-09 after the PR #18 review · **Decided by:** brtran97 · **Source:** conversation 2026-12-08 and 2026-12-09, PR #18 review, `results/inpainting/background_count/corrected.json`
**Decision:**
- Report the classifier's shares (by region count and by text area) and a corrected estimate beside them.
- **Correction:** each predicted label's regions are re-split by the hand-check's P(true | predicted), then summed by true label.
  - **line_art uses each dataset's own hand labels.** Its confusion differs sharply by dataset (E1-18).
  - **The other labels pool both datasets.** They agree across datasets, and OpenMantra has 1 usable dark_fill tile.
  - **Area weighting:** for the area-weighted shares, each hand tile is weighted by its box area.
- **Intervals:**
  - 95% intervals come from resampling the hand labels within each predicted label (10,000 replicates, seed 0). None is given where no replicate varies (dark_fill).
  - Each label's agreement gets a Wilson 95% interval.
  - A **floor** per label is the share with that label's own precision at its Wilson lower bound, every other fraction at its estimate. The bootstrap can't show this uncertainty for a label whose hand labels all agree (white 25/25, dark_fill 24/24).
- `too_small` regions are left out of the shares; the white share is also given assuming they're all white.

**Why:**
- The classifier's errors are measured, not assumed, and the correction shows whether the headline survives them.
- The PR #18 review found three problems with the first version:
  - It pooled line_art although the per-dataset fractions clearly differ. The plan's own rule was to pool unless they differ.
  - Its white interval silently left out the white label's precision, the largest uncertainty.
  - It applied count fractions to areas, although the misread white tiles are 2.5–3.7× smaller.

**Alternatives:**
- A Dirichlet posterior for each label's confusion row (the reviewer's suggestion): rejected. With about 15,000 regions predicted white, the prior's pseudo-counts in never-seen categories decide the interval, e.g. white 93.7 [78.8, 93.8], with the point estimate at the edge of its own interval.
- Labeling ~75 more tiles predicted white to raise the floor: not done; the user chose to report the bound.
- Fully pooled (the first version): white 93.7% / 97.5%; kept in `corrected.json` as `count_pooled`.

**Outcome:**
- White corrected to 96.7% [94.3, 98.4] (Manga109) and 96.7% [96.0, 97.4] (OpenMantra), at least 85.0% / 83.9%.
- Art types together are about 3% of regions (6–8% of text area).
- dark_fill has no bootstrap interval.

**Report:**
- Experiments: the distribution table, giving white as "about 97%, at least ~84–85%".
- Caveat: see the index.
- Also say that the synthetic test split is 69% art types, so an unweighted "all types" average over it is not representative of real pages.

### E1-21: Real-page residual-text score
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-residual-text-runner.md`, PR #19
**Decision:**
- **Unit:** each comic-text-detector block on the *input* page (the region the method was asked to clean). Manga109 blocks ≥ 50% covered by a COO sound-effect polygon are neither inpainted nor scored (PL-4). Manga109 annotation boxes are not used.
- **Same crop everywhere:** each region is read with manga-ocr on the same crop (block box + 4 px pad) on the input and on every output.
- **Gate, on outputs only:** a region counts only if the detector finds text there again: an output block covering ≥ 50% of the smaller box, or ≥ G raw text-mask pixels in the box (G: E1-22). The input isn't gated (each region is a block and would always pass).
- **Count:** letters and digits (Unicode L*/N* after NFKC) are the headline count. Punctuation and symbols are a separate column.
- **Cap:** each region's count is capped at its own input count.
- **Main number:** residual ratio = Σ letters out / Σ letters in (a ratio of sums, like group PSNR from the mean MSE).
- **Also reported:**
  - share of regions flagged
  - letters left per page, over all pages of the set (pages with no regions count as 0)
  - an OCR-free raw-pixel ratio (Σ raw text-mask px out / in), which also catches text-like marks that aren't characters
- **Kept as checks:** the uncapped and the ungated counts.
- **No white-fill row on real pages** (E1-8). The input page's own count is the reference.
- **Outputs:** inpainted pages are saved as lossless PNG on Explorer (~6 GB), so pages can be rescored without inpainting again. Tracked files hold counts only: no coordinates, no OCR text.

**Why:**
- **The gate:** without it, manga-ocr reads 40–70% as many letters on cleaned pages as on the originals (debug and train pages), so ungated OCR measures the OCR, not the inpainting.
- **The cap:** manga-ocr reads whole invented sentences from a few leftover dots; a dots-only region with 0 letters was read as 15. A region can't keep more text than it had. On 20 train pages the cap lowered the totals by 5–15%.
- **The unit:** detector blocks match the pipeline. Text the detector never found is a detection error, the same for every method (D-4).

**Alternatives:**
- Ungated OCR: rejected (above).
- Counting punctuation in the headline: rejected; leftover ……… would count as much as a word.
- Scoring Manga109 GT boxes: rejected (above).
- JPEG outputs to save disk: rejected; compression changes what the detector finds, so rescoring wouldn't match the run.

**Report:**
- Methods: the score definition.
- Caveats (index):
  - The score likely undercounts (it reuses the detector; measured by E1-25). Outcome: readable leftovers were rare, but visible fill artifacts were common and mostly invisible to the score (E1-25, E1-28).
  - manga-ocr invents text in partial crops (hence the cap).
  - OpenMantra has no SFX annotations, so its sound effects are scored like text.
  - The score measures whether text goes away, not fill quality (smudges and wrong textures are measured on the synthetic set).

### E1-22: Residual-text gate threshold G = 20 raw pixels, set on train pages
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** conversation 2026-12-09, `configs/data/real_pages.yaml`
**Decision:** `gate.min_raw_px` = 20, with no box-area fraction. The SFX cutoff stays at 0.5 (the pipeline's `mark_sfx`).
**Why:**
- **How it was set:** on 20 seeded Manga109 **train** pages (big-lama and community LaMa, three masks), using a sheet of every region flagged only by raw pixels, sorted by count (174 tiles).
  - Below ~10 px the outputs were mostly clean.
  - From ~10–30 px most showed leftover furigana, dots or smudges.
- **No tuning on the evaluation pages:** no scorer setting was tuned on the 324 pages (as E1-19).
- **The ranking doesn't depend on G:** community LaMa with the box mask flagged far more regions than big-lama (at the placeholder G = 100: 100 vs. 33 of 350) at every G from 0 to 300.
- **The SFX cutoff barely matters:** only 2 of 356 train-page blocks sat between 0.3 and 0.5 coverage.

**Alternatives:** G = 30 or 100 (stricter; they drop the visible furigana and dot leftovers); an SFX cutoff of 0.3.
**Report:** Methods (one line, giving the train-page check).

### E1-23: Frozen real-page set
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** `python -m src.experiments.inpainting.real_pages freeze`
**Decision:** `configs/data/real_pages.csv` (SHA-256 `2e04ac74…`) holds every OpenMantra page (214) plus 10 pages per Manga109 test title (110), drawn with seed 0 from pages with at least one annotated text box (E1-11). It lists ids only. Every run records the list's SHA-256, and `compare` / `check make` refuse runs on another list. A `--limit-per-dataset` run records the SHA of the pages it actually ran.
**Why:** a fixed, reproducible set. Pages without text would only add zeros (57 of the 1,093 test pages have no text box).
**Report:** Methods.

### E1-24: Real-page statistics: paired bootstrap over pages, per dataset
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-residual-text-runner.md`, PR #19 review
**Decision:**
- **Resampling:** pages are resampled with replacement, one stratum per dataset. OpenMantra and Manga109 are reported separately, never pooled.
- **Pairing:** every method and mask shares the same page draws, so differences (method vs. method at each mask, mask vs. mask within a method) are paired.
- **Ratios:** ratios of sums are recomputed in each replicate.
- **Per background type:** groups use the same whole-page draws. They get **no interval** when the type sits on fewer than 2 pages or any replicate has a zero denominator. In practice that means types on fewer than ~12 pages, since a replicate misses a type on k pages with probability ~e^(−k), and 10,000 replicates almost surely include one at k ≤ 10.
- **No multiple-comparison correction.**

**Why:**
- **The page is the unit,** as in E1-9.
- **The zero-denominator rule stays,** kept after the PR #19 review. Dropping the replicates that miss a type (a conditional bootstrap) would make sparse art-type intervals look tighter than they are. Those rows are descriptive.

**Report:** Methods. Caveats: pages within a title are correlated; art-type rows on few pages have no interval.

### E1-25: Hand-check of the residual-text score (blind)
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** conversation 2026-12-09
**Decision:**
- **Sample:** 20 seeded pages from the frozen set (10 OpenMantra, 10 Manga109), excluding the pages shown on the `--debug` overlays.
- **Combos:** each page is shown at one method × mask combo, cycled so all 9 appear on both datasets.
- **Tiles:** every scored region is a tile with input | output side by side (220 px each), shuffled across pages.
- **Labels:** one labeler: `0` clean, `t` readable leftover text, `m` marks or fragments, `x` unclear.
- **Blind:** the method, mask, score flag and OCR text appear on neither the sheet nor `labels.csv`.
- **Reported, with Wilson intervals, overall and by dataset, method and mask:**
  - recall P(flagged | t)
  - P(letters counted | t), the headline's own undercount
  - P(flagged | t or m)
  - false flags P(flagged | 0)

**Why:**
- **Blind, unlike the background check:** a visible score would anchor the labels toward agreeing with it, and agreement is exactly what would hide an undercount.
- **Input | output:** on art backgrounds, a leftover can only be told apart from the original art next to the input.
- **Shuffled tiles:** so one page's look doesn't carry over to its neighbours on the sheet.

**Outcome (2026-12-09):** 225 tiles on 20 pages, all 9 combos (`results/inpainting/stage1_real/hand_check.json`; details in `docs/exp1_findings.md`).
- **Labels:** `0` 100, `m` 122, `t` 1, `x` 2.
- **Readable leftover text is rare:** 1 of 223 labeled tiles (0.4%, Wilson 0.1–2.5%), a C2 box-mask tile, which the score flagged. Recall on `t` is 1/1, so it can't be estimated (Wilson 21–100%).
- **False flags:** 1/100 (1.0% [0.2, 5.5]).
- **`m` as applied:** the labeler used it for any visible defect, both fragments of the old lettering and fill artifacts that don't match the original art (smooth blended patches, misaligned fills). Most `m` tiles are artifacts.
- **Flagged among `t` or `m`:** 30/123 (24% [18, 33]). On 92 of the 122 `m` tiles the output's raw text mask is empty, so no gate setting could catch them. The share is 44% for C2's `t`/`m` tiles (23/52) and about 10% for C0's and C1's: the score catches text-like artifacts.
- **Not an undercount:** the 24% is "the share of visibly imperfect regions the score flags", not an undercount of leftover text.
- **The design question moved:** the planned undercount question ("how much readable text does the score miss?") has a different answer than expected: there is almost no readable text to miss. Instead, the check showed what the score doesn't measure (E1-28).

**Report:** Methods + Caveat (one labeler; `m` mixes text fragments and fill artifacts; the hand-check is not paired across methods).

### E1-26: Qualitative figures show selected cases, chosen by a stated rule
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-qual-grid.md` (three plan reviews), `src/experiments/inpainting/qual_grid.py`
**Decision:**
- Qualitative figures are built from the saved stage-1 outputs and `per_sample.csv`, with nothing rerun.
- Samples are chosen by a rule that can be reproduced: filters (`--where`), an order (`--sort` worst/best on a score or a paired gap between runs) and a count. The JSON sidecar records the rule.
- **The caption states that rule** (e.g. "the 12 white bubbles where C2 trails C1 most on LPIPS, box mask"). Figures chosen by worst or best score are presented as illustrations of a measured effect, never as typical outputs. An overview figure uses a seeded random draw per background type.
- Each tile shows a square around the evaluation region plus 32 px by default. At 512 px the C2 marks and the tight-mask halos are too small to see.
- Figure 4 (dark fill) keeps only crops where C1 has the higher SSIM, then sorts by the PSNR gap. Sorting by the SSIM gap alone picked 3 of 6 crops where PSNR also favoured C1, which would not show the split.

**Why:** worst-case grids make any method look bad. Stating the rule lets a reader check it against the tables, and the sidecar lets anyone regenerate the figure.
**Report:** Experiments (figure captions). Caveat: qualitative figures show cases selected by score, not typical outputs.

### E1-27: Licensed pixels stay out of git (figures)
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-qual-grid.md`
**Decision:**
- `qual_grid` writes a figure and its sidecar only to a path git ignores. The check is `git check-ignore`, and it fails closed: anything but "ignored" refuses, and a path outside any repo is allowed with a warning. The default is `results/debug/qual_grid/`.
- The sidecar lists the Manga109 titles shown. Manga109 has no author names, so authors are looked up per title for the required "courtesy of [Author]" credit.

**Why:** the Manga109 license forbids redistribution, and the repo becomes public after submission. A figure committed by mistake would have to be scrubbed from history.
**Report:** Not reported (licensing practice). Figures in the report carry the author credit and the Manga109 citation.

### E1-28: The real-page score measures text removal, not fill quality; Telea's low score isn't read as "cleaner"
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** conversation 2026-12-09 (after the hand-check), `docs/exp1_findings.md`
**Decision:**
- **What the report claims:** the residual-text score is reported as "text the detector still recognizes after inpainting", a measure of whether text is gone. It is not a measure of fill quality, which comes from the synthetic set (PSNR / SSIM / LPIPS).
- **Claims the report makes from it:**
  - readable leftover text is rare for every method (hand-check)
  - C2 adds text-like marks, most with the box mask (41.7% OpenMantra, 18.3% Manga109)
  - pixel_dil5 is the best mask for C0 and C1
- **Claim it does not make:** that Telea cleans better than big-lama. Telea scores lowest at every mask, but its fills are visibly wrong on lines, tone and grey, and the score can't see them.
- **Hand-check shares per method and per mask** are given as descriptive context only, since they aren't paired.
- **For stage 2, open question (answered by E1-37, 2026-12-10):** how H3 ("lower residual-text score on real pages") is tested. With pixel_dil5, C1 already leaves < 1% of letters, so the score has little room to show a C3/C4 gain. To be settled in the stage 2 plan (e.g. a paired human artifact rating on real pages, or H3 restated on the masks where the score has room).

**Why:**
- **Hand-check (E1-25):** 1 readable tile in 223, but visible artifacts on 55%. The score flags 24% of those, mostly C2's text-like ones.
- **Telea by eye:** the labeler noticed Telea's smooth blended patches as distinct and out of place before unblinding, and 16 of Telea's 27 Manga109 box-mask tiles are `m`. Telea spreads neighbouring colours, so its fills contain nothing text-like for the detector.
- **C0 vs. C1 by eye:** they leave marks on about the same share of tiles (47% vs. 48%; C2 71% `t`/`m`), while the score separates them.

**Alternatives:**
- A paired human check of all 9 combos on the same regions before the write-up: deferred to stage 2, where it can cover C1 / C3 / C4 too.
- Reporting the score without the C0-vs-C1 caveat: rejected.

**Report:** Experiments (how the real-page table is read) + Limitation (no fill-quality measure on real pages; the hand-check is one labeler and not paired).

### E1-29: Stage 2 training code: our own loop around upstream LaMa modules
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-training-code.md`, PR #21
**Decision:**
- C3 and C4 are trained by our own plain-PyTorch loop (`src/experiments/inpainting/lama_train/`) in the main `tip` env.
- It imports LaMa's generator, discriminator and loss modules unchanged from `advimman/lama` (Apache-2.0), cloned at `786f5936` into `third_party/lama` by `download_models.py --train` (pinned, never vendored).
- Only the loss composition is ported: about 80 lines of upstream `trainers/default.py`, with line references in `losses.py`.
- Hyperparameters are big-lama's (`big-lama-with-discr/config.yaml`), restated in our code; a test checks them against that file:
  - L1 on known pixels (10, 0 on missing)
  - non-saturating adversarial loss 10 with R1 (gp_coef 0.001, `mask_as_fake_target`)
  - feature matching 100
  - ResNetPL 30

**Why:**
- Upstream's trainer needs a 2021 stack (PL 1.2.9, Hydra 1.1, torch ≤1.10), which can't share the `tip` env (torch 2.7.1 on Explorer). No maintained fork exists: every fork checked pins the same stack.
- We need full control of the mask samplers and the C3/C4 pairing, plus exact resume.
- The released config also breaks under the current upstream trainer: it names the perceptual loss `segm_pl`, while the trainer reads `resnet_pl` with a default weight of 0, so the loss would be dropped silently. We map it explicitly.

**Verification** (2026-12-09, Mac CPU; `results/inpainting/stage2_release_check/summary.json`):
- (a) The release generator's 989 tensors equal `big-lama.pt`'s, name by name.
- (b) Upstream `FFCResNetGenerator` with those weights reproduces `big-lama.pt` exactly: max float difference 0.0 on 20 test crops.
- (c) Our TorchScript export of it, loaded through `LamaInpainter`, matches `big-lama.pt` with no uint8 differences at 512×512, 248×320 and an OpenMantra page (1176×832 padded), and leaves the pixels outside the hole unchanged.
- (d) Per-term gradients on a C4-style batch:
  - L1 is exactly 0 in the hole.
  - ResNetPL, adversarial and feature matching reach the hole.
  - The G step writes no D gradients.
  - R1 is finite and nonzero.

**Alternatives:** (A) upstream's trainer in a separate legacy env with our dataset patched in; (B) a maintained fork (none exists).
**Report:** Methods (implementation paragraph: "our own training loop around the official LaMa modules; the loss composition is ported from upstream and checked against the release").

### E1-30: Starting weights: the official `big-lama-with-discr` release, fresh Adam
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-training-code.md`, PR #21
**Decision:**
- C3 and C4 start from the official `big-lama-with-discr/models/best.ckpt` (PL 1.2.9, epoch 23, step 575,000): generator, discriminator (`pix2pixhd_nlayer`), and the perceptual loss's ADE20k ResNet50 encoder.
- It's downloaded from the Hugging Face per-file mirror `camenduru/big-lama`, pinned by SHA-256. Its CRC32 equals the official Google Drive zip entry's (`9f5770ef`), so it's byte-identical to the release.
- The checkpoint has no optimizer state, so Adam starts fresh for both conditions.
- Loaded with a restricted unpickler after the SHA-256 check: only tensors and plain containers; the pickled omegaconf and PL objects become inert placeholders.

**Why:**
- It's the only release with the discriminator. The plain `big-lama` release has none.
- Its generator is the one C1 evaluates (E1-29 (a)–(c)), so C1 → C3/C4 differs only by fine-tuning.

**Report:** Methods (starting point; "the released checkpoint contains no optimizer state, so Adam is reinitialized").

### E1-31: C4's losses compare against a hybrid reference
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-training-code.md` (section 7), PR #21
**Decision:** G gets `input * (1 - M)`. Every loss compares G's raw output against `ref = M * target + (1 - M) * input`, i.e. the clean scan inside the training mask M and the input outside it. D(real) is `ref`. For C3 (and C4 with a box mask) input equals target, so this is upstream's loss exactly.
**Why:**
- Upstream is self-supervised: one image is both input and target. In C4 they differ inside E but outside M, where text halos remain (blur, JPEG ringing, anti-aliased edges).
- `ref` is the best output reachable under inference compositing, which pastes the outside pixels back. Known-pixel L1 stays upstream's identity-to-input loss.
- The perceptual and adversarial losses judge a fill next to the leftover halos, the "blend with leftover text pixels" signal C4 is meant to learn.
- With `ref` as D's real, halos are labeled real and can't become a shortcut for spotting fakes.

**Alternatives:** the clean target everywhere. Rejected: L1 would train G to erase halos outside the hole, which inference throws away, and G would be trained against clean surroundings it never sees at inference.
**Report:** Methods (C4 training objective).

### E1-32: One generator forward per batch
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-training-code.md` (section 4), PR #21
**Decision:** The loop runs G once per batch and gives `predicted.detach()` to the D step.
**Why:** this is the standard GAN loop and nearly halves G compute. Upstream (PL 1.2.9, two optimizers) re-runs G for the D step *after* the G update, which also updates G's BatchNorm statistics twice.
**Report:** Methods (one sentence: a deviation from upstream's trainer).

### E1-33: Precision policy for fine-tuning
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-training-code.md` (section 4), PR #21
**Decision:**
- If mixed precision is used, FFC's Fourier units run in fp32 with autocast off (`fft_in_fp32`, training only; exports are unpatched fp32).
- D runs in fp32 in both steps, because the R1 penalty's `autograd.grad` isn't covered by GradScaler.
- ResNetPL is measured both ways.
- **AMP vs. fp32 is decided in the debug fine-tune by a stated rule:** AMP if it's ≥1.3× faster per image (or the only way the planned batch fits) *and* its first ~500 steps of losses track fp32 within run-to-run noise; otherwise fp32 with gradient accumulation.
- C3 and C4 use the same choice.

**Why:**
- The P100 has no tensor cores, so AMP mostly saves memory.
- cuFFT fp16 needs power-of-two sizes, and spectral magnitudes can overflow fp16.
- This refines CLAUDE.md's "use fp16 mixed precision" into a measured rule.

**Report:** Methods (precision, once measured).

### E1-34: ResNetPL runs in eval mode with the release's running statistics
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** conversation 2026-12-09 (PR #21 discussion), `upstream.FrozenResNetPL`
**Decision:**
- The perceptual loss's ResNet50 encoder is frozen and runs its BatchNorm in **eval mode**, in training and in validation.
- Its weights and running statistics come from the release's `loss_segm_pl` (the statistics as they stood at the end of big-lama's training), not the CSAIL file's.
- Same for C3 and C4. `bn_mode="train"` stays in the code but is unused.

**Why:**
- In eval mode a crop's loss doesn't depend on the other crops in its batch, the batch size, or gradient accumulation, and training and validation compute the same loss.
- The prediction and target are normalized on the same scale. In train mode each is normalized by its own batch statistics, so a shift that moves a whole channel across the batch goes unseen.
- Resume needs nothing extra.

**Found (2026-12-09):** big-lama itself was trained with this encoder in train mode. In the release, all 165 learned tensors equal the CSAIL file, but all 110 BN running means/variances differ, and `num_batches_tracked` is 1,150,000 (2 × 575,000 steps). Upstream calls `impl.eval()` only in `__init__`, and PL's `model.train()` undoes it.

**Alternatives:**
- Train mode, as big-lama actually ran: exact continuity of the loss the generator converged under, and statistics recomputed on manga. Rejected for its batch dependence and the separate normalization.
- Eval mode with the CSAIL (ADE20k) statistics. Rejected: the release's are closer to what big-lama's generator was trained against.

**Report:** Methods (one sentence: "unlike the released training run, whose perceptual-loss encoder ran with batch statistics, we keep it in eval mode").

### E1-35: C4 trains on pixel text masks dilated by a random 0–8 px
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-train-split.md` (Exp. 1 plan open decision 2)
**Decision:** each (sample, epoch) draws an integer dilation d uniform in 0..8 and dilates the sample's pixel text mask with the same square kernel as the evaluation region E. No box masks in training; boxes remain an inference condition (H4).
**Why:** covers tight masks that leave soft stroke edges and outline halos next to the hole (the leftover-pixel case on real pages) through loose ones that cover the whole text, always in the shape of text. A box at a random position is nearly a C3 sample and would dilute the C3 vs. C4 difference.
**Report:** Methods.

### E1-36: C3's random masks: LaMa strokes and boxes at the paired C4 area
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-train-split.md`, `lama_train/masks.py`
**Decision:**
- Shape: big-lama's mask grammar (brush-stroke random walks or rectangles, 50/50 per sample; 1–5 strokes of 1–5 segments, or 1–3 boxes), ported from upstream `masks.py` with an explicit seeded RNG. As upstream, each stroke drifts one way (even strokes left, odd strokes right); the first version flipped per segment, which the PR #22 review caught before any training.
- **Area paired per sample:** for each (seed, epoch, sample), C3 draws the same dilation as C4, takes the area A of C4's mask, and grows primitives (sizes scaled to the area still to fill) until its own area is within ±10% of A.
- Placement: anywhere on the crop minus an 8 px margin; for white-bubble samples, inside the bubble interior polygon eroded by 2 px (the polygon's 1 px rim holds anti-aliased outline pixels). If A exceeds 90% of that region, the goal is capped there and the sample flagged.
- Seeds: mask streams keyed by (seed, epoch, sample, stream); the dilation stream is shared by C3 and C4.
- Measured on the train split (`mask_stats`, 2 epochs, 14,808 draws; `results/inpainting/stage2_masks/`): every uncapped C3 mask is within ±10% (14,791 of 14,791), in every background type; C3/C4 area ratio p5 / p50 / p95 = 0.917 / 0.999 / 1.065. 17 draws were capped (0.4% of white-bubble draws; their ratio median 0.88). C3 bubble masks are 100% inside the eroded interior. C4 masks cover a median 3.3% of the crop (p5 0.7%, p95 10.6%). Strokes 49.9%.

**Why:** big-lama's own masks cover 10–50% of a 256 image; text masks cover ~0.1–25% of a 512 crop (test split: median 1.5% undilated, 4% at 8 px). Without matching, "text masks win" could just mean "smaller holes are easier" (Exp. 1 plan, Held fixed). Pairing per sample is stricter than matching the distribution and easy to verify.
**Alternatives:** match only the area distribution (looser; needs histograms to show); upstream's sizes as is (far larger holes than C4's).
**Report:** Methods. Also state the two placement differences that remain: on art types C4's text sits only on homogeneous patches of the type while C3's holes go anywhere on the crop (as in LaMa's training); C4's mask leaves the bubble interior on 0.3% of train draws (large dilations), C3's never does.

### E1-37: H3 on real pages is tested on the pixel and box masks; a human artifact rating only if time allows
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** conversation 2026-12-10 (stage 2 Part B plan); answers E1-28's open question
**Decision:**
- **H3** ("the C4 > C3 gain holds on real pages") is tested with the residual-text score on the **pixel** and **box** inference masks, with the same paired page bootstrap as stage 1 (E1-24). pixel_dil5 is still reported, but not used to test H3.
- **What each mask tests:**
  - `pixel` is the direct test of C4's expected advantage: with a tight mask, stroke edges and outline halos stay outside the hole, and the model has to fill so that it blends with them.
  - `box` mainly tests that a model doesn't redraw text-like marks inside a large hole (C2's failure). A low box score only rules out such marks. Telea scores 0.33% / 0.66% there with blurry smears (E1-28), so box results are read together with the qualitative grid.
- **Optional, only if time allows after step 5:** a small blind paired artifact rating of C1 / C3 / C4 on the same real regions, labeled by brtran97. If it isn't done, fill quality on real pages is shown only qualitatively.

**Why:** C1 leaves room for a gain only on the tight and the box masks. Residual ratio (letters left / letters in), OpenMantra / Manga109: pixel 2.56% / 5.73%, box 1.99% / 6.06%, pixel_dil5 0.27% / 0.98% (`results/inpainting/stage1_real/`). The score can't see fill artifacts (E1-25, E1-28), and a human rating costs labeling time that may not exist before the deadline.
**Alternatives:** a human rating as the required H3 test (measures what shows, but costs labeling time); H3 on pixel_dil5 (almost no room: C1 already < 1%).
**Report:** Methods (H3 test on pixel and box) and Limitation (no fill-quality measure on real pages unless the rating is done; box results need the figures).

### E1-38: Training budget 9,000 steps, run in two legs; the 9,000-step final is reported, 6,000 is the fallback
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** conversation 2026-12-10 (stage 2 Part B, option C), PR #26
**Superseded in part by E1-39** (the intermediate budget and the fallback moved from 6,000 to 4,000 steps). The 9,000-step budget and the reporting rule stand.
**Decision:**
- **Budget:** C3 and C4 each train 9,000 optimizer steps (~9.7 epochs of 925 steps at effective batch 8), on P100. That is just below the 10–15 epochs planned for option C, chosen to get results sooner.
- **Two legs:** each run trains to 6,000 steps (`--max-steps 6000`), writes a full export, and is then resumed to 9,000. The learning rate is constant (no schedule), so the legs give the same training as one 9,000-step run, up to GPU nondeterminism.
- **Evaluation at 6,000:** both 6,000-step exports are evaluated on the synthetic test set and the real pages (P100, like stage 1) before leg 2, as an intermediate budget.
- **What is reported, fixed before any test numbers exist:** the 9,000-step final is the headline result for H1–H3. The 6,000-step results are reported as an intermediate budget (6,000 vs. 9,000). **Only if the 9,000-step final can't be evaluated by the deadline** are the 6,000-step results reported as the main result, labelled as such. The choice is never made by comparing test numbers.
- **Extending past 9,000** is allowed only for both runs together, decided on time available, not on test numbers. Changing the budget at 6,000 (e.g. if the white-bubble guard fails on val) is decided on val only.

**Why:** results are needed quickly. The 6,000-step evaluation gives a complete results table ~4 h earlier, at the cost of ~1 h 15 min of training delay. Fixing the reported budget now keeps the test set out of model selection (step 5 evaluates each run's fixed-budget final, never the best checkpoint on val).
**Alternatives:** 11,000 steps (~12 epochs, the plan's target; ~2 h more per run); one 9,000-step leg with no intermediate evaluation (~1 h 15 min sooner); a val-curve-only preliminary at 6,000.
**Report:** Methods (budget, legs, constant LR). Experiments (6,000 vs. 9,000 as an intermediate point). Caveat if the fallback is used.

### E1-39: The intermediate budget and the fallback are 4,000 steps, not 6,000
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** conversation 2026-12-10 (step 4, leg 1)
**Decision:** Replaces the 6,000-step parts of E1-38.
- **Legs:** leg 1 was stopped by signal at steps 3,921 (C3) and 3,907 (C4), with checkpoints saved, and resumed to exactly 4,000 (`--max-steps 4000`). Leg 2 resumes both runs from 4,000 straight to 9,000; there is no 6,000-step export.
- **Evaluation at 4,000:** both 4,000-step exports are evaluated on the synthetic test set and the real pages (P100) before leg 2, as the intermediate budget.
- **Reporting, fixed before any test numbers exist:** the 9,000-step final stays the headline. The 4,000-step results are reported as an intermediate budget, and as the main result **only if** the 9,000-step final can't be evaluated by the deadline.

**Why:** test-set numbers ~2 h 15 min earlier than at 6,000. Only validation-split numbers had been seen when this was decided (val is the tuning split; no test numbers exist yet). The stop and resume use the checkpoint path verified exactly in the B1 chain test (same step and data cursor).
**Alternatives:** keep 6,000 (E1-38); evaluate at both 4,000 and 6,000 (~1 h 15 min more training delay).
**Report:** Methods (legs, intermediate budget). Caveat if the fallback is used.

---

### E1-40: Stage 2 settings by minimal tuning (option C): fixed defaults, two short C3 pilots, a fixed step budget
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** plan `2026-12-10-stage2-partB-option-c.md` (local), PR #26
**Decision:**
- The full tuning sweep planned for the debug fine-tune (AMP check, D BatchNorm measured, three learning rates × 3k steps, a plateau-based budget) is replaced by **option C**:
  - upstream-derived defaults for everything except the learning rate (E1-41, E1-42, E1-44, E1-46);
  - two 2,000-step **C3** pilots at two learning rates, run in parallel, with a pass gate (E1-43);
  - one fixed integer step budget shared by C3 and C4 (E1-45; the value is E1-38).
- **Settings are tuned on C3 only and reused unchanged for C4.** C4 never ran a pilot. `train_c3.yaml` and `train_c4.yaml` differ only in `condition` and `run_name` (a test checks this).

**Why:** no deadline was recorded and results were wanted as soon as possible. The full sweep needed ~1.5–2 days of wall clock before C3/C4 could start; option C needed about half a day. Tuning on C3 favours, if anything, the random-mask baseline. That makes a C4 > C3 result conservative.
**Alternatives:** A, the full sweep (approved earlier); B, compressed (3 LRs × 2k steps, plateau budget, 24 h cap); B′, two LRs in one wave, then a fixed epoch budget. All of them came later or cost more GPU time for the same final runs.
**Report:** Methods (training settings) + Caveat: "settings at upstream-derived defaults (fp32, D BatchNorm in train mode); learning rate 0.03× big-lama's from-scratch rates, chosen over 0.1× on a 2k-step C3 pilot; fixed step budget, final export evaluated; tuned on C3, reused for C4".

### E1-41: fp32 training; the E1-33 AMP check wasn't run
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** option C plan; bench `results/inpainting/stage2_bench/`
**Decision:** C3 and C4 train in fp32. Only fp32 was benchmarked, so E1-33's AMP rule (≥1.3× faster and loss curves within noise) was never tested.
**Why:** the P100 has no tensor cores, so AMP mostly saves memory. Effective batch 8 already fits in fp32 through accumulation (E1-42), and skipping the check saved a bench and a loss-curve comparison.
**Report:** Methods (one line: "trained in fp32").

### E1-42: Effective batch 8 as micro-batch 2 × 4 accumulation steps; G BatchNorm frozen, D BatchNorm in train mode
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** bench (P100 job 12562041), PR #26
**Decision:**
- Effective batch 8, held fixed whatever the GPU. On the 12 GB P100: micro-batch 2 × 4 accumulation steps.
- `bn_g` frozen: the prior from PR #21, where train-mode BN at batch 2 raised known-pixel error from 0.017 to 0.325.
- `bn_d` in train mode, upstream's default. The rule set in advance: train if the largest fp32 micro-batch is ≥ 2, frozen if it is 1.

**Why:** fp32 bench on P100: micro 1 × 8 3.90 s/step (5.2 GB), **micro 2 × 4 3.57 s/step (9.2 GB)**, micro 4 out of memory. Data wait ≤ 0.06%. Peak memory at the first Adam step was 11.7 GB, and both runs got past it.
**Report:** Methods (batch 8 by gradient accumulation; BatchNorm modes).

### E1-43: Learning rate 3e-5 / 3e-6 (G / D), chosen by a pre-set pilot gate; 1e-4 / 1e-5 failed the white-bubble guard
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** pilots 12562613 / 12562614 (P100), `results/inpainting/stage2_tune/compare_pilots_step2000/`
**Decision:**
- Two C3 pilots, 2,000 steps each, val every 500 steps:
  - 1e-4 / 1e-5 (0.1× big-lama's from-scratch 1e-3 / 1e-4);
  - 3e-5 / 3e-6 (0.03×).
- **The gate, fixed before the pilots ran,** on the validation split (352 crops × pixel, pixel_dil5 and box). Every point must hold:
  1. Stable: finite losses, `gen_l1` not rising over steps 1k–2k.
  2. D healthy over the last 500 steps: real/fake gap ≥ 0.1, else E1-44's rule.
  3. **White-bubble guard:** the paired page-bootstrap interval of white_bubble LPIPS(2k) − LPIPS(0) doesn't lie above 0, on both pixel_dil5 and box. Fine-tuning must not make the easy, dominant case (~97% of real text, E1-20) worse.
  4. Gain over C1: val LPIPS pixel_dil5 at 2k is below step 0.
- Choice rule, also fixed in advance: keep 1e-4 unless it fails the gate, or unless 3e-5 is better at 2k with a paired interval excluding 0.

**Why:**
- **1e-4 fails point 3** on pixel_dil5: +0.0016 [+0.0003, +0.0031] (box +0.0039 [−0.0002, +0.0093]). It passes points 1, 2 and 4.
- **3e-5 passes all four:**
  - white guard pixel_dil5 −0.0003 [−0.0010, +0.0005], box −0.0003 [−0.0019, +0.0013];
  - gain on all crops pixel_dil5 −0.0041 [−0.0059, −0.0024];
  - D gap 0.38, R1 46% of D's loss;
  - `gen_l1` .0842 → .0791 → .0765.
- Head-to-head at 2k (3e-5 − 1e-4): pixel_dil5 −0.0016 [−0.0028, −0.0005], box −0.0049 [−0.0069, −0.0030].
- The white-bubble rise was driven by 4–5 crops. It also showed in the 3e-5 pilot (0.0019 at step 500 → 0.0028 at 2k, pixel_dil5), so the guard was re-run on val at 4,000 steps before leg 2. Both runs passed (C3 −0.0004 [−0.0011, +0.0004], C4 −0.0008 [−0.0016, −0.0002], pixel_dil5).

**Alternatives:** a third LR (1e-5), or longer pilots (option A/B).
**Report:** Methods (LR and how it was chosen, on val only) + the E1-40 caveat.

### E1-44: R1 weight `gp_coef` 0.001 (upstream); the pre-set fallback to 0.00025 wasn't triggered
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** option C plan, decision 6; pilot `metrics.csv`
**Decision:** keep big-lama's `gp_coef` 0.001, the value it used at 256 px. The fallback, fixed in advance: if D's real/fake gap fell below 0.1 while R1 made up more than 80% of D's loss (over-regularised at 512 px), switch both conditions to 0.00025 after a 1,000-step check.
**Why:** in the chosen pilot over steps 1.5k–2k, the gap was 0.38 and R1 made up 46% of D's loss, so D was neither collapsed nor over-regularised. The 1e-4 pilot showed a gap of 0.56 and R1 at 23%. The 512 vs. 256 R1 factor was therefore never measured.
**Report:** Methods (one line).

### E1-45: A fixed step budget replaces the plateau rule; the final export is evaluated, never the best val checkpoint
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** option C plan (point 4), PR #26; value in E1-38
**Decision:**
- C3 and C4 train to the same integer `max_steps`.
- `train.py` exports, and writes `final_<step>.pt` plus `DONE`, only at `step == max_steps`. A self-stop or a crash exports nothing.
- Step 5 evaluates that export. Val (every 1,000 steps) is used for curves and the white-bubble guard only, never to pick a checkpoint.

**Why:**
- A wall-clock stop would leave C3 and C4 at different steps, because C3's mask sampler is costlier.
- Choosing the best checkpoint on val would add a selection step that differs between conditions.
- Val pixel_dil5 LPIPS was nearly flat from ~1k steps on (steps 1k–9k: C3 0.1048–0.1060, C4 0.1046–0.1074; 9k: C3 0.1051, C4 0.1046). On that mask the exact stopping step matters little, though the test set still moved slightly on screentone between 4k and 9k (`docs/exp1_findings.md`).

**Alternatives:** plateau × 1.5 with a cap (options A/B), or best-val checkpoint.
**Report:** Methods.

### E1-46: Training GPU P100 (same type as evaluation); no augmentation, 512 crops
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** B2 decision (bench + `gpu_wait.sh`, 07:03)
**Decision:**
- C3 and C4 (and the pilots) train on P100 (`--gpu p100`). E1-14 is unchanged: the training GPU could have differed from evaluation's P100, and here it doesn't.
- No data augmentation. Crops are used at their native 512 × 512, as generated (S-12), with a fresh mask per (sample, epoch) (E1-35/E1-36).

**Why:**
- **GPU:** V100 is 1.98× faster per step (micro 4 × 2, 1.80 s/step), but at 07:03 no V100 was free (one pending; earliest single V100 ~09:33, and the pilots and C3‖C4 need two). P100s were mostly idle and finish about as early.
- **No augmentation:** flips or rescaling would change screentone frequencies, and downscaling destroys screentone (CLAUDE.md). Variety comes from 7,404 samples (2,493 clean windows × variants) and per-epoch masks. 9,000 steps is ~9.7 passes, so ~3 views per window per epoch.

**Report:** Methods (hardware line; data).

### E1-47: Step 5 evaluation setup, fixed before any stage 2 test numbers
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** PR #25 (step 5 prep), PR #27 (pins), `tests/test_stage2_eval.py`
**Decision:**
- **Configs:** `c3.yaml` / `c4.yaml` equal C1's `big_lama.yaml` except for `run_name`, the weights (the run's final export) and the SHA-256 pin. The 4,000-step configs (`c{3,4}_step4000.yaml`) differ from those only in run name, weights and pin. Tests check both.
- **Baseline:** stage 1's C1 runs (`big_lama`, `big_lama_real`; same P100 type, same test data) are reused, not rerun. The step-0 val sanity check matched `run_eval` on big-lama within float tolerance (max per-sample LPIPS difference 1.8e-5).
- **Comparisons:** one paired page bootstrap over {C1, C3, C4} per stage and budget (synthetic: `compare.py`; real pages: `real_pages compare`).
- **Headline for H1/H2, fixed 2026-12-10 before any results:** LPIPS on pixel_dil5, `background = all`, then per background. H3 is E1-37.
- **Pins:** the 4,000-step pins lived in course-folder config copies during the run and are committed with the results. The 9,000-step pins were committed (PR #27) before the 9,000-step evaluation ran.

**Why:** C1 → C3/C4 then differs only in the weights, and fixing the headline before any results keeps the choice of metric out of the outcome.
**Report:** Methods (evaluation protocol).

### E1-48: C5 (the community model fine-tuned with text masks) is not run
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** conversation 2026-12-17 (after step 5)
**Decision:** The optional C5 is dropped. Exp. 1 reports C0–C4.
**Why:**
- H1–H3 are answered by C1, C3 and C4.
- The community checkpoint holds only the generator. C5 would therefore train against a freshly initialized discriminator, so it isn't a controlled match for C4, which starts from the release discriminator (E1-30).
- It would cost about a day (~10 h training on a P100, ~1 h evaluation, plus a code change), better spent on the write-up and integration.

**Alternatives:** run C5 with the same 9,000-step budget and settings as C4.
**Report:** Limitation / future work (one sentence: whether text-mask fine-tuning also helps a model already adapted to manga, C2, is untested).

### E1-49: No human artifact rating on real pages; E1-37's limitation stands
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** conversation 2026-12-17 (after step 5); closes E1-37's optional item
**Decision:** The optional blind paired artifact rating of C1/C3/C4 on real regions (E1-37) isn't done. H3 rests on the residual-text score (pixel and box masks), and real-page fill quality is shown only in qualitative figures.
**Why:** labeling time goes to the write-up. The H3 result on the score is already clear on all four pre-set tests (C4 − C3 between −1.45 and −2.96 points, all significant).
**Report:** Limitation: the real-page result shows that C4 leaves less text-like residue, not that its fills look better. Fill quality is measured on the synthetic set only (E1-28).

### E1-50: The real-page figure's rows: largest C3 − C4 gap plus a random draw, one region per page
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** plan `2026-12-17-real-page-grid.md` (two reviews), `src/experiments/inpainting/real_grid.py`
**Decision:**
- Report figure F3 shows real **OpenMantra** regions (not Manga109: no author lookup, and the detector was trained partly on Manga109-s, D-4) as input | C1 | C3 | C4, with each output's letters left / letters in from `per_region.csv` and no OCR text.
- Rows, fixed before any output image was looked at: per inference mask (pixel, then box), the **2** regions with the largest positive letters_out(C3) − letters_out(C4) (ties: more letters_in, then book, page, region id as integers); then per mask **1** seed-0 random region among those with letters_in > 0; **at most one region per page across the figure**.
- Tiles use `qual_grid`'s square crop around the detector box (32 px pad, 256 px), as in the synthetic figures. The box is outlined on the input tile: on box rows it is the hole, on pixel rows only the scored region (the hole is the detector's text mask inside it).
- The gap rows favour C4 by construction; the caption also gives the direction counts over all 1,599 OpenMantra regions: C4 leaves fewer letters than C3 in 43 regions vs. 4 (pixel) and 60 vs. 8 (box). The random rows show the typical case: all three models leave 0 letters on ~94% of regions with text.

**Why:** E1-26's rule (a stated, reproducible selection); the random rows keep the figure from reading as typical. One region per page avoids rows from the same page.
**Alternatives:** the hand-check tile (box + 24 px pasted into a white square; leaves wide blank strips for tall or wide boxes); Manga109 pages; selection by eye (rejected).
**Report:** Experiments (F3 caption: the rule, the direction counts, the outline note, OpenMantra credit with "cropped and inpainted").
**Update (PR #30, 2026-12-17):** the drawing changed, not the rule. The input tile now outlines the true hole in red (rebuilt from the run's detector cache and checked against `hole_px`) and the scored region in blue, and rows are labelled tight mask / box mask.

### E1-51: Figure 1 (tight mask) rows selected by big-lama's failure
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** Exp. 1 write-up plan (local); figure sidecar `F1_tight_mask.json`
**Decision:** the report's tight-mask figure shows the two white-bubble and the two dark-fill test crops with the largest C1 MAE inside E under the tight pixel mask (`MeteoSanStrikeDesu_081_00`, `Nekodama_051_00`, `HisokaReturns_002_01`, `MeteoSanStrikeDesu_039_00`). Columns: input, target, C1, C3, C4. It replaces stage 1's tight-mask figure (C1 and C2 only) and the earlier idea of rows from the "C4 best" sheet.
**Why:** selecting by C1's failure, not by C4's result, keeps the rule from flattering C4. One figure shows both the ghost-text failure and how the fine-tuned models respond to it.
**Report:** Figure 1 caption states the rule (E1-26).

### E1-52: Figure 2 (C2's stray marks): box mask only, four bubbles from the marks sheet
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** Exp. 1 write-up plan (local); figure sidecar `F2_c2_stray_marks.json`
**Decision:**
- Figure 2 shows rows 1, 3, 4 and 5 of `c2_bubble_marks`: the 12 white bubbles with the largest C2 − C1 box-mask LPIPS gap. Row 2 (`Nekodama_045_00`) is left out as a near-duplicate.
- Box mask only. The caption adds that the marks also appear with the dilated mask, on partly different bubbles (mean bubble LPIPS 0.054 dilated, 0.061 box).
- The caption says "four white bubbles with a large C2\* − C1 LPIPS gap" and doesn't give the reason for the omitted row.

**Why:** a single mask keeps the figure small. The sentence on the dilated mask stops it from suggesting that dilation fixes the marks (`docs/exp1_findings.md`, "the marks are erratic across masks").
**Report:** Figure 2 caption.

### E1-53: Secondary comparison: C3 and C4 against the community model (post hoc)
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** Exp. 1 write-up plan (local); `results/inpainting/stage2_{synth,real}_vs_c2/`
**Decision:**
- Paired page bootstraps of C3 and C4 against C2 on the synthetic split (every metric, mask and background) and on real pages (residual ratio): 10,000 replicates, seed 0, Mac CPU, the same `compare` tools as stage 2.
- Reported as a secondary result: one paragraph in Results, every cell in the appendix.

**Why:** readers will ask whether fine-tuning beats the off-the-shelf manga model that translation tools already use. The question was added after the main results were known, so it is not a pre-set hypothesis. Showing every cell, including those where C2 wins (screentone, line art), guards against quoting only favourable ones.
**Report:** Results (secondary paragraph), Appendix (full table), Caveat (post hoc; C2's training data is undocumented, E1-3).

### E1-54: Telea on dark fill, split by how flat the art under the hole is (post hoc)
**Date:** 2026-12-18 · **Decided by:** brtran97 · **Source:** Exp. 1 write-up (user's observation from the figures); `src/experiments/inpainting/flatness.py`, `results/inpainting/telea_flatness/`
**Decision:** report that Telea's lead over big-lama on dark fill with the tight mask sits on flat backgrounds.
- **Flatness:** the standard deviation of the clean target's grey levels inside the hole.
- **Split:** the 38 crops split at the median flatness, with the near-uniform ones (std < 4) counted separately; Spearman's rho relates flatness to the LPIPS gap.
- **Result:** Telea is better on all 11 near-uniform crops and on 17 of the 19 flattest, but on only 6 of the other 19. Mean LPIPS Telea / C1 is 0.307 / 0.427 on the flat half and 0.215 / 0.187 on the other. rho −0.64 (p 1.4×10⁻⁵).

**Why:** the average alone ("Telea is better on dark fill": 0.261 vs. 0.307, winning on 23 of 38) misdescribes typical outputs. Where the art has edges or shading, Telea's smears look far worse than LaMa's fills. The split was chosen after the outputs had been seen.
**Report:** Results (zero-shot paragraph), Caveat (post hoc).

### E1-55: Figure credits
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** Exp. 1 write-up plan (local); `plans/report/figures/CREDITS.md` (local)
**Decision:**
- Manga109 pages in figures credit each title's author ("courtesy of …") with the name as the official Manga109 source lists it, in Japanese, and cite Manga109.
- OpenMantra pages credit the dataset (Hinami et al., AAAI 2021), CC BY-NC 4.0, noting that the pages are cropped and inpainted.

**Why:** Manga109's license requires the author credit (CLAUDE.md, Datasets and licenses). Giving the names as the source lists them avoids romanization errors.
**Report:** every figure caption. LaTeX needs CJK support for the names.

### E1-56: H4 is reported against its pre-set wording
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** Exp. 1 write-up plan (local)
**Decision:** Methods states H4 as fixed before training ("the best inference mask depends on the model"). Results reports what was found: "the best mask depends on the background more than on the model".
- The dilated mask is best on average for LaMa.
- On screentone and line art every method scores better with the tight mask.
- On white bubbles the tight mask is far worse.
- The model matters on dark fill, where C4 gains half as much from dilation as C1–C3.
- The blind real-page hand-check ranks the masks the same way: visible marks on 25% / 59% / 71% of dilated / tight / box tiles.

**Why:** rewording the hypothesis after the fact would hide that the result only partly matches it.
**Report:** Results (H4 paragraph).

### E1-57: C3/C4 weights published on the Hugging Face Hub, gated with automatic approval
**Date:** 2026-12-18 · **Decided by:** brtran97 · **Source:** PR #34, plan `2026-12-18-public-release.md` (local)
**Decision:**
- **Public, gated repo:** `brtran97/translate-in-place-lama`, with automatic approval. Users accept academic, non-commercial terms (no redistribution; cite us, LaMa and Manga109) and give an affiliation.
- **Contents:** the 9,000-step exports (E1-38), the 4,000-step intermediate exports (E1-39), their sidecar JSONs, a model card and the terms.
- **Download:** `download_models.py --finetuned [final|all]` checks each file against the SHA-256 pin in `configs/inpainting/c{3,4}*.yaml` and the sidecar.
- **Training state:** the full checkpoints at 9,000 steps (generator, discriminator, optimizers, RNG and data cursor) and the Explorer Slurm logs are in a separate **private** repo, `brtran97/translate-in-place-train-state`, so training can resume after the course folder is deleted. The 4,000-step full checkpoints, the rolling checkpoints and the pilots were dropped.

**Why:**
- The weights were trained on Manga109-derived crops, and Manga109's license allows academic use only. brtran97 considers publishing them for academic use acceptable; the gate records that each user accepted those terms.
- Automatic approval needs no one to approve requests after the course.
- The 4,000-step numbers are reported, so their weights are published too.

**Alternatives:** fully public (ignores the academic-only term); private (no one could reproduce the results); manual approval.
**Report:** Not reported (model availability). The repo was created private, uploaded, checked (Hub SHA-256 = pins), then gated and made public.

## E2: Experiment 2, translation (ButterJZ)

*Owner: ButterJZ. The entries below are the original plan as recorded in CLAUDE.md; the owner updates or supersedes them.*

### E2-1: Context window comparison (original plan)
**Date:** 2026-11-09 · **Decided by:** both (original plan) · **Source:** CLAUDE.md
**Decision:**
- Conditions: sentence-level vs. the previous k bubbles prepended (k = 0, 2, 4), plus an LLM given full-page context.
- Data: OpenMantra.
- Metrics: BLEU, chrF, COMET, with bootstrap or paired significance tests.
- A qualitative error analysis (pronouns, dropped subjects, tone).

**Report:** Methods / Experiments.

### E2-2: COMET in a separate environment
**Date:** 2026-11-16 · **Decided by:** both · **Source:** PR #5, CLAUDE.md
**Decision:** `unbabel-comet` gets its own environment (`requirements-comet.txt`) and scores saved translations as a separate step.
**Why:** COMET 2.2.x pins transformers < 5 and numpy < 2, which conflict with the main environment.
**Report:** Not reported.

### E2-3: Blind pooled grading as the decision metric; COMET and chrF reported only
**Date:** 2026-12-08 · **Decided by:** Claude (research session, owner's mandate) · **Source:** `docs/translation_research/findings.md`, `scripts/translation/judge_pack.py`
**Decision:** Translation systems are compared by blind, pooled, four-level grades (acceptable = good or minor) with paired sign tests and page-clustered bootstrap CIs. COMET and chrF are reported but do not decide anything.
**Why:** on dev, COMET put Sugoi (0.734) above Hy-MT3 with context (0.733), while blind grades put Hy-MT3 9 points ahead. A second judge agreed with the first on 97–98% of strings (kappa 0.94).
**Alternatives:** COMET-only (rejected, above); human grading (not available at this scale).
**Report:** Methods (evaluation) and Caveats (the judge is an LLM).

### E2-4: Held-out comparison pre-registered
**Date:** 2026-12-08 · **Decided by:** Claude · **Source:** `docs/translation_research/preregistration.md`
**Decision:** Every method was chosen on three dev works. The 316 archived held-out targets were graded only after the systems, settings and hypotheses (H1–H4) were frozen. The student addendum was frozen before its held-out wave.
**Report:** Methods.

### E2-5: Recommended translator: Hy-MT3-7B with a background-context prompt, picked by fit
**Date:** 2026-12-09 · **Decided by:** Claude (recommendation; the owner decides whether the pipeline changes) · **Source:** `findings.md`
**Decision:** Recommend Hy-MT3-7B (Q4_K_M) with the previous 4 and next 2 bubbles as background, with Sugoi as a second candidate chosen by fit (fit-aware COMET-MBR, or Hy-MT3 when it fits at >= 12 px, else Sugoi).
**Why:** held-out acceptable 88.0% vs Sugoi 79.4% (CI [0.030, 0.147]); the fit-aware selection keeps 86.7% and cuts bubbles needing a font below 12 px from 13.6% to 5.1%.
**Alternatives:** Qwen3-8B (76.6%, worse than Sugoi); JParaCrawl (52.7% on dev); Sugoi with a zero-shot context prefix (worse); whole-scene "doc" and "concise" prompts (no dev gain).
**Report:** Experiments (main table), Discussion.

### E2-6: Context content does not explain the gain
**Date:** 2026-12-09 · **Decided by:** Claude · **Source:** `findings.md`
**Decision:** Report context as a null result. Real vs shuffled context: Hy-MT3 9 fixes / 7 breaks; distilled Sugoi 5 / 3. Major referent errors are unchanged (17 vs 15). The gain comes from the model and the background-style prompt.
**Report:** Experiments and Discussion; this answers the original E2-1 question.

### E2-7: Distilled Sugoi as the lightweight option
**Date:** 2026-12-09 · **Decided by:** Claude · **Source:** `findings.md`, `scripts/translation/train_sugoi.py`
**Decision:** Sugoi V4 fine-tuned on 29,966 Hy-MT3 translations of Manga109 dialogue reaches 85.4% held-out (Sugoi 79.4%, CI [0.019, 0.099]) with an identical architecture and runtime. Weights stay local (not committed).
**Report:** Experiments.

### E2-8: Context-need subsets (exploratory)
**Date:** 2026-12-17 · **Decided by:** Claude, at the owner's request · **Source:** `docs/translation_research/context_subsets_plan.md`, `context_subsets_findings.md`
**Decision:** Re-analyse the held-out grades on the bubbles that need context.
- Labelling: Claude subagents labelled every bubble blind to candidates and grades. A second labeller relabelled 80 bubbles: 95% agreement, kappa 0.69.
- Result: 42 of 316 bubbles (13%) need context, and they hold about a third of Hy-MT3's errors.
- Even where the needed information is in the prompt, real context does not beat shuffled context on them.
**Why:** a context effect could be diluted by the many bubbles that translate fine alone.
**Report:** Discussion (exploratory; post hoc on an unsealed set).

### E2-9: Page-level pairwise evaluation; E2-6 holds per bubble only
**Date:** 2026-12-17 · **Decided by:** Claude, at the owner's request · **Source:** `docs/translation_research/page_eval_plan.md`, `page_eval_findings.md`
**Decision:** Add a blind page-level A/B comparison of all 84 held-out pages.
- Every pair is judged in both orders by different subagents, with a Sugoi positive control.
- Real context beats shuffled context: 35 / 17 pages, p = 0.018. Shuffled context beats no context: 39 / 20.
- E2-6 is narrowed: context content does not show per bubble, but it does show at page level (pronoun, speaker and set-up consistency).
**Why:** per-bubble grading cannot see consistency across bubbles. Readers read whole pages.
**Alternatives:** human page judgments (not done; the main caveat).
**Report:** Experiments and Discussion.

### E2-10: Translate the whole page at once (dev, confirmed on held-out)
**Date:** 2026-12-17 · **Decided by:** ButterJZ (goal: make both modes benefit from context), run by Claude · **Source:** `docs/translation_research/context_formats_findings.md`
**Decision:** The candidate for `best` is `hymt3_page`: one request per page, with numbered lines and the bubbles just before the page (with their English) as background. `hymt3_hist` is dropped.
- `hymt3_hist` shows earlier English pairs per bubble.
- On the 124 dev pages, judged blind at page level, `hymt3_page` beats `hymt3_ctx` 75 / 29 (p < 0.0001). `hymt3_hist` does not beat it (28 / 38).
**Why:** the gain comes from the model writing the page as one coherent answer. It is also one request per page instead of one per bubble.
**Held-out confirmation** (plan frozen before the run): on 84 pages, `hymt3_page` beats `hymt3_ctx` 49 / 19 (p = 0.0004). It also beats a control with the same format but random bubbles (`hymt3_mix`) 50 / 21 (p = 0.0008), while `hymt3_mix` vs `hymt3_ctx` is 26 / 37 (n.s.). So the gain comes from the page content, not the list format. `best` now uses `format: page`. `hymt3_page` is the teacher for re-distilling `fast`.
**Report:** Experiments (exploratory follow-up).

### E2-11: Page image as context through scene notes: no gain on dev
**Date:** 2026-12-17 · **Decided by:** ButterJZ (test whether the image helps), run by Claude · **Source:** `docs/translation_research/image_context_plan.md`, `image_context_findings.md` (research only, not in the pipeline)
**Decision:** `best` stays text-only (`hymt3_page`).
- A local Qwen3-VL-8B wrote per-page scene notes: speakers, addressees, genders and references, from the numbered page image. The notes were added to the whole-page prompt.
- On the 124 dev pages, judged blind, `hymt3_page_vis` vs `hymt3_page` is 44 / 50 (p = 0.61). Against the same prompt with another page's notes it is 41 / 48.
- No held-out run.
**Why:** the notes fix some pronouns when they are right, but the 8B vision model often misattributes speakers. Hy-MT3 follows wrong notes as readily as right ones.
**Alternatives:** notes limited to scene, gender and names; confidence-filtered notes; a larger vision model (not run).
**Report:** Experiments / Limitations (negative result).

### E2-12: Picture hints and chapter glossary: hints no effect, glossary not confirmed on held-out
**Date:** 2026-12-17 · **Decided by:** ButterJZ (asked for picture disambiguation plus a character table), run by Claude · **Source:** `docs/translation_research/image_context_plan.md` part 2, `image_context_findings.md` part 2 (research only, not in the pipeline)
**Decision:** `best` stays `hymt3_page`. Neither picture hints nor the glossary is added.
- Picture hints from Qwen3-VL-8B: 16 flags on 926 dev bubbles, none a real word-sense fix. `page_gv` vs `page_g` is 28 / 34 on dev (p = 0.53).
- Glossary: `page_g` vs `page` is 52 / 26 on dev (p = 0.004), but 28 / 24 on held-out (p = 0.68). Against another book's glossary it is 36 / 22 (p = 0.087, not significant after Holm). The held-out run followed a plan frozen before it.
**Why:** the glossary fixes name spellings that vary across pages. The dev drafts had many such names; the held-out drafts had few. The 8B model also misreads rare kanji names and lists the author credit as a character.
**Alternatives:** a glossary from a stronger model or supplied by the user; a glossary only when drafts disagree (not run).
**Report:** Experiments / Limitations (negative result).

---

## PL: Pipeline

### PL-0: Translation quality modes in the final pipeline
**Date:** 2026-12-17 · **Decided by:** ButterJZ (owner's request), implemented by Claude · **Source:** `configs/pipeline/final.yaml`, `src/pipeline/translate.py`
**Decision:** `--quality` picks one of three modes. Each translator sees a page's bubbles in reading order.
- `fast`: the distilled Sugoi, the default.
- `best`: Hy-MT3-7B through a local llama.cpp server.
  - It was first set up with the previous 4 and next 2 bubbles on the page, one request per bubble.
  - Since E2-10 it sends one request per page, with the end of the previous page as background (`format: page`), at about 1.1 s per page.
  - Lines that fail validation retry with the per-bubble prompt, then the plain prompt, then fall back to `fast`.
- `nllb`: the proposal's baseline.
**Why:**
- `fast` scores 85% vs. 79% for stock Sugoi. It costs about 50 ms per bubble on CPU, against 380 ms for NLLB.
- `best` scores 88% and reads better at page level, but it needs a 7B model on a GPU. On the 84 held-out pages (626 bubbles), with an RTX 4080 Laptop and 8 server slots, it took 0.68 s per page on average (at most 1.67 s), against 0.40 s for `fast` on CPU. 624 replies passed validation and 2 fell back to `fast`.
- Stock Sugoi is not offered: it is no faster than `fast` and worse.
**Report:** Methods (system) and Demo.

**Superseded in part by PL-6** (public release): `final.yaml` now defaults to `nllb`, and `best` falls back to `nllb` on the CPU. The modes themselves and Exp. 2's numbers are unchanged.

### PL-1: TorchScript big-lama for inference
**Date:** 2026-11-15 · **Decided by:** brtran97 · **Source:** PR #4
**Decision:** Load LaMa as a TorchScript export, run at native resolution, and pad to a multiple of 8.
**Why:** the original `advimman/lama` repo pins old library versions. Downscaling destroys screentone.
**Report:** Methods.

### PL-2: Default mask is the pixel mask dilated 5 px
**Date:** 2026-11-15 · **Decided by:** brtran97 · **Source:** PR #4
**Decision:** The pipeline inpaints the detector's pixel mask dilated by 5 px. Box mode is available through the config.
**Report:** Methods (pipeline description).

### PL-3: Typesetting fits the expanded text box
**Date:** 2026-11-15 · **Decided by:** brtran97 · **Source:** PR #4
**Decision:** English is fitted to the detected text box enlarged by about 20%, in an OFL font (Comic Neue), horizontal only. Fitting to the bubble shape is a stretch goal.
**Report:** Methods / Limitation.

### PL-4: Sound effects out of scope
**Date:** 2026-11-15 · **Decided by:** both · **Source:** PR #4, CLAUDE.md
**Decision:** Sound effects drawn into the art are neither translated nor sent to inpainting; the COO polygons only mark them.
**Report:** Limitation.

### PL-5: Punctuation-only bubbles passed through; NLLB with `no_repeat_ngram_size`
**Date:** 2026-11-15 · **Decided by:** brtran97 · **Source:** PR #4
**Decision:** Bubbles that contain only punctuation skip translation. NLLB decodes with `no_repeat_ngram_size` set.
**Why:** NLLB looped on short exclamations and invented text for punctuation-only bubbles.
**Report:** Methods (a footnote).

### PL-6: Public defaults: big-lama with `--inpainter` presets; `final.yaml` defaults to `nllb`
**Date:** 2026-12-18 · **Decided by:** brtran97 (ButterJZ agreed; he may change the translation default later) · **Source:** PR #34, `docs/public_release.md`
**Decision:**
- **Inpainting:** big-lama stays the pipeline's default. `--inpainter big-lama|c3|c4|telea` picks an Exp. 1 condition, reading its weights and SHA-256 pin from `configs/inpainting/`. `--mask pixel|box` and `--dilate N` override the mask.
- **Translation:** `configs/pipeline/final.yaml` defaults to `quality: nllb`, and `best` falls back to `nllb`, loaded on the CPU (`fallback_device: cpu`).
- **High priority for ButterJZ:** one of his translators becomes runnable from the README and replaces NLLB in the demo image.

**Why:**
- With the default mask (pixel + 5 px), C1, C3 and C4 score about the same, and big-lama needs no Hub login. C4's advantage shows with `--dilate 0` or `--mask box`, which the README explains.
- `fast` needs the local-only distilled Sugoi, so a fresh clone couldn't run the old default.
- `best` builds its fallback at startup: `fallback: fast` made it fail without the Sugoi. On a GPU, an NLLB fallback would take ~2.5 GB next to the ~9.5 GB llama.cpp server, hence the CPU.
- Reading the example sheets, brtran97 found NLLB's English clearly poor, in line with Exp. 2's results.

**Alternatives:** C4 as the default inpainter (needs a login, and it is no better with the default mask).
**Report:** Not reported. Exp. 2's runs used `fast`, so its numbers are unchanged.

---

## I: Infrastructure and reproducibility

### I-1: Explorer HPC instead of Colab
**Date:** 2026-11-16 · **Decided by:** both · **Source:** PR #5
**Decision:**
- GPU work runs on Northeastern's Explorer, on `courses-gpu` (P100/V100, 24 h jobs).
- torch 2.7.1 with CUDA 11.8 builds, the only ones that support both the course GPUs and transformers 5.
- A100/H200 nodes are opt-in only.

**Report:** Methods (hardware), with the GPU type logged per run.

### I-2: Every run is config + seed, with results as CSV/JSON
**Date:** 2026-11-09 · **Decided by:** both · **Source:** CLAUDE.md
**Decision:**
- Each experiment reads a config.
- It writes `results/<experiment>/<run>/` with the config copied in, the seed, the device, and the commit.
- The summary file is written last, so a run without one is incomplete.

**Report:** Reproducibility statement.

### I-3: Repo private now, public after submission
**Date:** 2026-11-09 · **Decided by:** both · **Source:** CLAUDE.md
**Decision:** No datasets, weights, or keys ever go into git. Before the repo goes public, scrub its full history.
**Report:** Not reported (code availability statement).

### I-4: Training checkpoints and resume across 24 h jobs
**Date:** 2026-12-09 · **Decided by:** brtran97 · **Source:** plan `2026-12-09-stage2-training-code.md` (section 5), PR #21; implemented with the training loop
**Decision:**
- **Saved state:** G, D, both Adam optimizers, the GradScaler, the step, the data cursor, all RNG states, the config and its hash, the git SHA, and the start checkpoint's SHA-256.
- **When and where:** saved only at optimizer-step boundaries, every ~30 min, to `$TIP_HOME/checkpoints/stage2/<run>/` in the course folder. Writes are atomic; the last 2 are kept, plus `final`.
- **Self-timed stop:** the loop reads the job's end time (`$SLURM_JOB_END_TIME`, falling back to `squeue`), saves, and exits ~15 min before it.
  - Backup: `--signal=B:USR1@600` to a backgrounded Python, with `wait || true`.
- **Job chain:** a serial job array (`--array=1-N%1`) on `courses-gpu`. The task that reaches `max_steps` writes `final` and a `DONE` marker.
- **Data order:** the epoch permutation is seeded by (seed, epoch) and each mask by (seed, epoch, sample). A resumed run and both conditions therefore see the same crops and masks in the same order.

**Why:** courses-gpu jobs end at 24 h, and IdleBot or a node failure can end one early. With these choices a lost job costs at most ~30 min, and resume is exact up to cuDNN nondeterminism.
**Report:** Reproducibility statement + Caveat (GPU runs aren't bit-exact because of cuDNN nondeterminism; the data order and masks are).

### I-5: Stage 2 runs: log layout, a chain test before training, a serial-array safety net, legs by signal
**Date:** 2026-12-10 · **Decided by:** brtran97 · **Source:** PR #24 (loop), option C plan, Part B log (local)
**Decision:**
- **Log layout per run** (`results/inpainting/stage2*/<run>/`):
  - `config.yaml` (resolved);
  - `metrics.csv` (every 10 steps);
  - `val.csv` and `val/step_*/{config.yaml,summary.json}`. Each check's `per_sample.csv` is gitignored but kept locally for `compare.py`;
  - `run_log.jsonl` (start, checkpoint, stop, resume events);
  - `export.json`, with the export's SHA-256, step, git SHA and settings hash.
  - Checkpoints and exports stay in the course folder, never in git.
- **Chain test before any training** (job 12561763): a 2-task serial array with a 20-min limit. Task 1 self-stopped at step 57 and saved. Task 2 resumed at step 57 with data cursor (0, 456) = 57 × 8, and `metrics.csv` stayed continuous with no duplicates.
- **Safety net:** every training run is submitted as `--array=1-2%1` even when one job fits the budget. Task 2 resumes after a node failure, or exits at once if task 1 wrote `DONE`.
- **Legs by signal:** to move a run's target mid-run, cancel the pending array task, send `scancel --signal=USR1 --batch` to the running one (save at the next step, exit 0), and resubmit with a new `--max-steps`. Used at 3,921 / 3,907 → 4,000 (E1-39). Exports and `export.json` are copied aside before resuming past a final, because the next final overwrites them.
- **Paths in records are repo-relative.** `upstream.rel()` keeps symlinked paths relative (PR #25). Records written on Explorer before that fix (the C3 pilots in `stage2_tune/`, and the 4,000-step real-page configs that point at the course-folder config copies) were rewritten to repo-relative paths before committing. Only path strings changed: `/courses/.../tip/{data,checkpoints}` became `data/` and `checkpoints/`, and the course-folder configs became `configs/inpainting/`.
- **The Explorer clone stays on one commit while a run trains** (e05c609 for all of step 4), so every checkpoint and export records the commit that trained it.

**Why:** a lost job then costs at most ~30 min, resume is exact (verified), and every reported number traces back to a config, a commit and a SHA-256.
**Report:** Reproducibility statement.

### I-6: `ctranslate2` deliberately not in `requirements.txt`
**Date:** 2026-12-17 · **Decided by:** brtran97 · **Source:** PR #31 review, plan `2026-12-17-partner-translation-pr.md` (local)
**Decision:** `ctranslate2` stays out of `requirements.txt`. A comment there and the README's "Translation quality modes" say why and what `--quality fast` / `best` need instead.
**Why:** installing it alone doesn't make `fast` run: it also needs MIT's manga-image-translator code (`third_party/`, run from its own `.venv`) and the local-only distilled Sugoi weights (`models/sugoi_ft/`). Its wheels target CUDA 12, while the Explorer env is torch cu118, so there it would likely fall back to the CPU. NLLB and the tests need nothing extra: the distilled Sugoi test skips without the model.
**Alternatives:** add it under Translation (rejected: it would suggest `fast` runs from the main env).
**Report:** Not reported.

### I-7: Public release: full history scrub, nothing to rewrite
**Date:** 2026-12-18 · **Decided by:** brtran97 · **Source:** plan `2026-12-18-public-release.md` (local)
**Decision:** The scrub that I-3 asks for was done before the flip. Nothing was rewritten.
**What was checked:**
- **Where:** a fresh `git clone --mirror` from GitHub: 149 commits, `main` and every `refs/pull/*`, all 762 blobs and 517 paths ever.
- **Secrets and personal data:** tokens and keys of every kind; `.env`, key and config files; absolute paths with usernames; personal names and emails in file contents.
- **Licensed text:** Manga109 and OpenMantra dialogue.
- **Notebooks and files:** notebook outputs in every version; binary files.
- **GitHub:** issue and PR bodies, comments and reviews; repo settings (Actions, secrets, webhooks, deploy keys).

**Findings:** none to remove.
- Only placeholders (`<user>`, `$USER`) appear where paths are documented.
- Dialogue appears only as short quotes. Tracked results hold aggregates only, in every version.
- The notebook never had outputs. No binary file was ever committed.

**Report:** Not reported.

### I-8: `constraints.txt` from a clean install; torch < 2.16; pinned detector and font
**Date:** 2026-12-18 · **Decided by:** brtran97 · **Source:** PR #34, PR #35
**Decision:**
- **`constraints.txt`:** `pip install -r requirements.txt -c constraints.txt`, where `constraints.txt` is the freeze of a clean Python 3.12 install that ran the README quickstart and the tests. Python 3.12+ is required.
- **torch:** `requirements.txt` keeps ranges, with `torch>=2.2,<2.16`.
- **Downloads:** comic-text-detector is cloned at commit `440b9785`, and Comic Neue comes from a pinned google/fonts commit with a SHA-256.
- **Removed:** `gradio` and `demo/` (P5).

**Why:**
- The clean install resolved torch 2.16, which removed `torch.jit.load`, `script` and `trace`. Every LaMa checkpoint here is TorchScript, so the pipeline couldn't load big-lama.
- Unpinned installs had already needed shims (numpy 2, transformers 5).
- numpy 2.5 has no Python 3.11 wheels.
- Every pin has a wheel or source package for macOS, Linux x86-64 and Windows amd64 on Python 3.12–3.14; the pipeline itself has run on macOS and Linux only. Explorer's env (3.11, torch 2.7.1 cu118) is set up separately by `setup_env.sh`.

**Alternatives:** exact pins in `requirements.txt` (too strict across platforms); no pins (breaks as packages move).
**Report:** Not reported.
