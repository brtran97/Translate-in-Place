# Decision log

The choices we made on this project: what we decided, why, and where it shows up in the report. It's the first place to look when writing the Methods, Experiments, and Limitations sections.

- **What goes here:** any choice that changes what we measure or how we report it: data, splits, models, metrics, statistics, hardware, scope, and the alternatives we turned down. Pure code-structure choices don't go here; they stay in the PRs.
- **When to update:** whenever a task finishes (one PR or one plan), add the decisions it made. Also add any decision made in a meeting or a discussion with course staff the same day. If a later decision replaces an earlier one, don't delete the old entry: mark it **Superseded by** the new ID, so the report can explain what changed.
- **Who:** both partners. Each person logs the decisions in their own area (see Ownership, P2). Exp. 2's entries are ButterJZ's to write.
- **Relation to other files:** CLAUDE.md holds the current rules for working in the repo; this file holds the history and the reasons. `docs/exp1_findings.md` holds observations (things we measured), not choices.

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
| E1-11 | The residual-text score reuses the same detector, so it likely undercounts leftover text. |
| E1-6 | Development numbers from the ONNX 24-crop baselines (PR #8) are not reported results. |
| PL-4 | Sound effects drawn into the art are out of scope. |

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

---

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
