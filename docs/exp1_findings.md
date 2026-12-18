# Experiment 1 (text removal): findings log

Observations from building and running the text-removal evaluation that may be useful for the report or the presentation. Each entry says what was measured, on what data, and how to reproduce it. Entries measured on fake data are marked as such, and need confirming on the real synthetic test set before they're reported as results.

## Reporting conventions

- **Group PSNR comes from the group's mean squared error**, not from averaging per-sample PSNR. Describe it in the report as "PSNR computed from the mean squared error over the group's samples". This is what `summary.json` reports. It keeps exact fills (MSE 0, where per-sample PSNR is undefined) in every group, so every condition is averaged over the same samples.
- **Confidence intervals for PSNR** resample the per-sample errors (MSE), recompute the mean MSE, and convert it to PSNR afterwards. Don't resample per-sample PSNR values.
- **All image metrics are scored inside the fixed per-sample region E** = box mask ∪ pixel mask dilated 5 px, the same for every method and inference mask (see CLAUDE.md, Core experiment 1).

## 2026-12-18: Telea beats big-lama on dark fill (tight mask) only where the art is flat (post hoc)

**Status:** measured on the synthetic test split (stage 1 runs), after the outputs had been seen (decision log E1-54). `python -m src.experiments.inpainting.flatness` → `results/inpainting/telea_flatness/` (Mac CPU, seconds).

**What we saw.** With the tight pixel mask on dark fill, Telea's mean LPIPS (0.261) is lower than big-lama's (0.307), but it wins on only 23 of the 38 crops. In the figures, Telea looked poor wherever the dark area had edges, shading or line art, and only matched or beat LaMa on flat black, where it just spreads the surrounding black into the hole while LaMa continues the glyph outline into bright ghost text.

**Measured** (flatness = standard deviation of the clean target's grey levels inside the hole):

| Dark-fill crops, tight mask | Telea better (LPIPS) | Mean LPIPS Telea / C1 |
|---|---|---|
| near-uniform, std < 4 (11) | 11 of 11 | — |
| flattest half (19) | 17 of 19 | 0.307 / 0.427 |
| other half (19) | 6 of 19 | 0.215 / 0.187 |

Spearman's rho between flatness and the C1 − Telea gap: −0.64 (p 1.4×10⁻⁵).

**Why it matters for the report.** "Telea is better on dark fill with the tight mask" is true on average but misdescribes typical outputs: both methods do poorly there (median LPIPS 0.24 and 0.28), and Telea's average lead comes from flat black crops where big-lama fails badly. Where the art varies, LaMa is better. Not "always": Telea still wins 6 of the 19 varied crops.

**Caveats:** post hoc split; 38 crops; flatness measured on the clean target, which no method sees at inference.

## 2026-12-11: stage 2, fine-tuned C3 / C4 on the synthetic test split and real pages (9,000 steps; 4,000 intermediate)

**Status:** measured. Two models: C3 (big-lama fine-tuned with area-matched random masks) and C4 (with text masks). Each was trained 9,000 steps on our synthetic train split with identical settings (E1-38 to E1-46; settings tuned on C3 only, E1-40), and the fixed-budget final export was evaluated, never a best-val checkpoint. Every evaluation ran on a Tesla P100-PCIE-12GB: the 9,000-step runs at commit 058d0e9 (Explorer jobs 12598553 synthetic, 12598554 real pages), the 4,000-step runs at e05c609 (jobs 12572543, 12572544). C1 = stage 1's zero-shot big-lama runs, same GPU type and data. The H1/H2 headline (LPIPS, dilated pixel mask, `all`) and H3's test (residual score on the pixel and box masks, E1-37) were fixed before any stage 2 test numbers.
- **Results:** synthetic `results/inpainting/stage2_synth/`, real pages `stage2_real/` (paired page bootstrap, 10,000 replicates). The 4,000-step intermediate exports (E1-39) are in `stage2_{synth,real}_step4000/`, and 4k vs. 9k is in `stage2_{synth,real}_4k_vs_9k/`.

**Synthetic test split, LPIPS inside E** (C1 / C3 / C4; 95% paired intervals for the differences):

| Mask | C1 | C3 | C4 | C3 − C1 (H1) | C4 − C3 (H2) |
|---|---|---|---|---|---|
| pixel dilated 5 px (headline) | 0.1001 | 0.0950 | 0.0953 | −0.0052 [−0.0071, −0.0033] | +0.0003 [−0.0009, +0.0016] |
| pixel (tight) | 0.2244 | 0.2047 | 0.1772 | −0.0198 [−0.0219, −0.0175] | −0.0275 [−0.0319, −0.0233] |
| box | 0.1466 | 0.1450 | 0.1452 | −0.0015 [−0.0040, +0.0009] | +0.0001 [−0.0018, +0.0018] |

- **H1 holds on the headline.** C3 − C1 is significant on screentone (−0.0103), line art (−0.0054) and dark fill (−0.0081). On white bubbles it's −0.0001 n.s.: C1 is already at 0.0025 there. C4 − C1 is −0.0048 [−0.0068, −0.0030]: significant on white bubbles (−0.0007), screentone (−0.0096) and line art (−0.0061), but **not on dark fill** (−0.0032 [−0.0087, +0.0022]). So per background, only C3 beats C1 on every art type.
- **H2 doesn't hold on the headline mask.** C3 and C4 tie overall and on every background. Closest: dark fill +0.0048 [−0.0002, +0.0111], white bubble −0.0006 [−0.0015, +0.0001].
- **With the tight pixel mask, text masks win clearly, on every background:** dark fill −0.0902, white −0.0317, line art −0.0121, screentone −0.0088, all significant.
  - In the figures, C1 and C3 redraw grey "ghost text" from the halo left outside the hole (the stage 1 failure, see the 2026-12-08 entry). C4 mostly leaves only a faint outline. All six of C4's largest wins are dark-fill crops (e.g. `HisokaReturns_002_01`: MAE 75.0 C1 / 65.7 C3 / 5.8 C4).
  - Fine-tuning with random masks (C3) only partly fixes this (C3 − C1 −0.0198).
- **Box mask on white bubbles:** C3 leaves faint grey specks in a few empty bubbles: 0.0037 vs. C1 0.0012 (+0.0025 [−0.0003, +0.0064], n.s.), with the worst crop at 0.142. C4 is cleaner than both: 0.0001, C4 − C3 −0.0036 [−0.0078, −0.0006], C4 − C1 −0.0011 [−0.0019, −0.0005]. It's a milder version of C2's stray marks.
- **4,000 → 9,000 steps:** small changes.
  - Headline: C3 −0.0009 n.s., C4 −0.0014 [−0.0023, −0.0006].
  - Tight mask: C3 −0.0020 (significant), C4 −0.0007 n.s. C4's white-bubble tight-mask score rose by +0.0024 [+0.0015, +0.0033].
  - Screentone, headline mask: C3 −0.0057 [−0.0088, −0.0029], C4 −0.0045 [−0.0074, −0.0021], both significant.
  - Box line art: +0.004 for both (worse).
  - **What already held at 4,000:** H1 and H2 on `all`, H1 on line art and dark fill (C3), the tight-mask C4 > C3 on every background, and C4's clean white bubbles with the box mask (C4 − C3 −0.0042 [−0.0096, −0.0006]). **What didn't:** H1 on screentone was not significant at 4,000 (C3 − C1 −0.0046 [−0.0112, +0.0016], C4 − C1 −0.0051 [−0.0111, +0.0007]). The 4k → 9k screentone gain made H1 significant on all three art backgrounds at 9,000.
  - The val curve on the headline mask was nearly flat from ~1,000 steps on (all 352 val crops, pixel_dil5, steps 1k–9k: C3 0.1048–0.1060, C4 0.1046–0.1074; at 9,000: C3 0.1051, C4 0.1046).

**Real pages, residual ratio** (% of input letters still found as text; OpenMantra 214 pages / Manga109 test 110 pages):

| Dataset | Mask | C1 | C3 | C4 | C4 − C3 (H3) |
|---|---|---|---|---|---|
| OpenMantra | pixel | 2.56 | 2.17 | 0.72 | −1.45 [−2.12, −0.88] |
| | box | 1.99 | 2.21 | 0.58 | −1.63 [−2.38, −1.00] |
| | pixel dilated 5 px | 0.27 | 0.22 | 0.24 | +0.02 [+0.00, +0.07] (not tested) |
| Manga109 test | pixel | 5.73 | 4.83 | 1.87 | −2.96 [−3.86, −2.13] |
| | box | 6.06 | 4.10 | 2.24 | −1.85 [−2.47, −1.27] |
| | pixel dilated 5 px | 0.98 | 0.65 | 0.59 | −0.06 [−0.19, +0.05] (not tested) |

- **H3 holds on all four pre-set tests** (pixel and box, both datasets). With the tight and the box masks, C4 leaves between a quarter and a half of C3's text-like residue (OpenMantra box 0.58 vs. 2.21%, Manga109 box 2.24 vs. 4.10%).
- **C3 − C1 is mixed:** significant on Manga109 (pixel −0.90, box −1.97, pixel_dil5 −0.33), not on OpenMantra (pixel −0.39 [−0.97, +0.19], box +0.22 [−0.43, +0.90]).
- With the dilated mask everything is already under 1%, as planned in E1-37.
- **Detector boxes can clip text** (seen in the real-page figure F3, OpenMantra `balloon_dream` p5 region 6, box mask): the box cuts through the right-hand column, half of each character stays outside the hole, and every model continues it into the fill. C4's count of 0 letters there is a grey smudge, not a clean fill. The synthetic box is built around the whole text, so the synthetic test never shows this.
- 4,000 → 9,000 on real pages: all four H3 conclusions (C4 − C3 on pixel and box, both datasets) already held at 4,000. Per model, on the H3 masks only one change is significant, and barely: Manga109 C4 pixel −0.23 [−0.45, −0.005] points (an improvement). The others are n.s. Outside H3, Manga109 C3 pixel_dil5 improved −0.24 [−0.41, −0.09]. `stage2_real_4k_vs_9k/` compares each model with itself; it doesn't test the change in C4 − C3.

**How to read it for the report.**
- **Training on text-shaped masks teaches the model to ignore the halo.** It's the only thing C4 does better than C3 on synthetic data, and the gain shows up exactly where a tight mask leaves stroke edges next to the hole. On real pages, the detector's pixel mask is tight and misses edges (architecture §8), so that is where C4 removes far more residue.
- **With a generous mask (dilated 5 px, the pipeline default) both fine-tuned models are equally good,** and both beat zero-shot big-lama on art backgrounds. So "text masks beat random masks" (H2 as worded) holds only when the mask doesn't already cover the halo. State it that way.
- **Practical upshot:** C4 is robust to the mask choice (tight-mask LPIPS 0.177 vs. C1 0.224), so it needs less hand-tuned dilation.
- **Caveats:**
  - The residual score measures text removal, not fill quality (E1-28). Box-mask results need the figures, and no human artifact rating was done (E1-37, E1-49).
  - Settings were tuned on C3 (E1-40).
  - The synthetic `all` is 69% art backgrounds, while ~97% of real text sits on white.
  - GPU training isn't bit-exact (I-4).

**Secondary, added after these results (E1-53):** C3 and C4 against the community model C2, every mask and background, in `results/inpainting/stage2_{synth,real}_vs_c2/`. C2 stays slightly ahead on screentone and line art; C3 and C4 are far cleaner on white bubbles and leave much less residue on real pages, except C3 on Manga109 with the tight mask (+0.91 points [+0.29, +1.55]).

**Reproduce:** README, "Evaluating C3 and C4 (stage 2, step 5)". Figures (gitignored, Manga109 crops): `results/debug/qual_grid/s2_9k_*.png` and `s2_4k_*.png`; each JSON sidecar lists the command and the titles to credit.

## 2026-12-09: stage 1 on real pages (residual-text score, C0–C2) and its blind hand-check

**Status:** measured on the frozen real-page set: all 214 OpenMantra pages plus 110 Manga109 test pages (`configs/data/real_pages.csv`, SHA-256 `2e04ac74…`), 3 inference masks.
- **Run:** all three conditions in one Explorer job (12523210) on a Tesla P100-PCIE-12GB at commit 1d19123, 1 h 31 min in total. The detector ran on CUDA for every input and output page.
- **Results:** `results/inpainting/{telea,big_lama,community_lama}_real/`, with the paired page bootstrap (10,000 replicates, seed 0, per dataset) in `results/inpainting/stage1_real/`.
- **Hand-check:** 225 tiles on 20 pages, labeled blind by the user the same day (`stage1_real/hand_check.json`).
- **Decisions:** decision log E1-21 to E1-25 and E1-28.

**What the score is** (E1-21):
- **Gate:** for each detector block on the input page, the detector runs again on the output. The block counts only if text is found there again (an output block, or ≥ 20 raw text-mask px).
- **Count:** manga-ocr reads the same crop on the input and on every output. Letters and digits are counted, capped at the block's input count.
- **Residual ratio** = Σ letters out / Σ letters in, per dataset. Lower is better.

**Residual ratio, % of input letters still found** (95% paired page-bootstrap interval):

| Dataset | Mask | Telea (C0) | big-lama (C1) | community LaMa (C2)* |
|---|---|---|---|---|
| OpenMantra (214 pages, 1,599 regions, 13,886 letters) | pixel | 0.42 [0.20, 0.70] | 2.56 [1.83, 3.37] | 4.59 [3.68, 5.61] |
| | pixel_dil5 | 0.12 [0.01, 0.25] | 0.27 [0.10, 0.49] | 12.70 [10.61, 14.93] |
| | box | 0.33 [0.13, 0.58] | 1.99 [1.43, 2.65] | **41.68** [38.42, 45.02] |
| Manga109 test (110 pages, 1,771 regions, 20,413 letters) | pixel | 1.17 [0.82, 1.56] | 5.73 [4.61, 6.93] | 3.92 [3.10, 4.83] |
| | pixel_dil5 | 0.30 [0.12, 0.52] | 0.98 [0.67, 1.32] | 4.85 [3.99, 5.81] |
| | box | 0.66 [0.37, 1.00] | 6.06 [5.12, 7.10] | **18.28** [15.70, 21.06] |

\* C2's training data is undocumented and may include Manga109 or OpenMantra. Manga109 numbers carry the caveat that the detector was trained partly on Manga109-s (D-4).

Share of regions flagged, same order (pixel / pixel_dil5 / box):
- **OpenMantra:**
  - C0: 1.2 / 0.4 / 1.3%
  - C1: 4.9 / 0.8 / 4.8%
  - C2: 9.7 / 29.4 / 60.0%
- **Manga109:**
  - C0: 3.2 / 1.2 / 2.5%
  - C1: 11.0 / 2.7 / 15.1%
  - C2: 9.1 / 17.2 / 40.4%

The OCR-free raw-pixel ratio ranks the conditions the same way. Every column is in `stage1_real/table.csv` (also letters per page and punctuation), and the paired differences are in `comparisons.csv`.

**Headlines from the score:**
- **C0 < C1 < C2 almost everywhere,** and every method difference excludes zero. The exception is Manga109 with the tight pixel mask, where C2 < C1 (−1.81 points [−2.56, −1.10]).
- **C2 with the box mask is far worst:** 41.7% on OpenMantra, 18.3% on Manga109. With the box mask, the whole detector block is inside the hole; only the OCR crop's 4 px margin lies outside it. So what the score finds is almost all text-like marks that C2 painted into the hole, not original text that survived. This is the synthetic finding that C2 draws marks into empty bubbles (entry below, 2026-12-08), now on real pages. Without the cap, the C2 box count would be 7,475 letters instead of 5,788 on OpenMantra.
- **Inference mask (H4):**
  - For C0 and C1, pixel_dil5 has the lowest ratio on both datasets. Every difference from it excludes zero except Telea's pixel_dil5 vs. box on OpenMantra (+0.22 [−0.03, +0.49]).
  - For C1, pixel vs. box doesn't separate.
  - For C2, the tight pixel mask is best on OpenMantra (box is worst by a wide margin). On Manga109, pixel and pixel_dil5 can't be told apart (+0.94 [−0.08, +1.96]).
  - For big-lama (C1) this matches the synthetic result: dilated pixel mask best, a tight mask makes LaMa redraw the text. C2 departs from its own synthetic result here: on the synthetic set the dilated mask was best for C2 too (LPIPS 0.105 vs. 0.216 with the tight mask), but on real pages the tight mask is best on OpenMantra.
- **Regions with no letters in:** 33 on OpenMantra and 38 on Manga109. All of them are punctuation-only. They add nothing to Σ letters in.
- **Other counts:**
  - Pages with no kept region: 5 OpenMantra pages, which have no bubbles.
  - Sound-effect blocks dropped by the COO rule: 45, all on Manga109.

**Blind hand-check** (E1-25; one labeler; tiles show input | output, with the method, mask, score flag and OCR text hidden):

| Label | Tiles | Score flagged |
|---|---|---|
| `t` readable leftover text | 1 (0.4% of 223 labeled, Wilson 0.1–2.5%) | 1 of 1 |
| `m` visible marks: leftover fragments or fill artifacts that don't match the original art | 122 (55%) | 29 of 122 (30 of 123 with the `t`): 24% [18, 33] |
| `0` clean | 100 | 1 of 100: 1.0% [0.2, 5.5] |
| `x` unclear | 2 | excluded |

- **Readable leftover text is rare, and the score finds what there is.** Only 1 tile of 223 had a readable character left: a C2 box-mask tile, which the score flagged. False flags are 1 in 100.
  - So the low C0/C1 numbers above are believable: very little readable text survives.
  - The score's recall on readable text can't be estimated from one tile (Wilson 21–100%), but there is almost nothing left for it to miss.
- **Visible artifacts are common, and the score isn't built for them.**
  - What `m` covers: as applied by the labeler, it covers fill artifacts (smooth blended patches, fills that don't line up with the surrounding art) as well as fragments of the old lettering. Most of the `m` tiles are artifacts, not text.
  - The score flags 24% of them. On 92 of the 122 `m` tiles the detector's raw text mask is empty, so no gate threshold could recover them: they don't look like text to the detector.
  - Don't report the 24% as an undercount of leftover text. It is "the share of visibly imperfect regions the score flags".
- **Where the flagged artifacts come from:** the score catches text-like artifacts. It flags 44% of C2's `t`/`m` tiles (23 of 52; `m` alone 22 of 51) but only about 10% of Telea's (3 of 30) and big-lama's (4 of 41), which have no `t`.
- **Telea: a low score doesn't mean a good fill.**
  - The labeler noticed, before unblinding, tiles with a smooth blended background that looked distinct and out of place. They were Telea. On Manga109 with the box mask, 16 of Telea's 27 tiles are `m`.
  - Tile 24 is an example: a smooth grey smear where a character sat near the bubble edge. The score gave Telea + box on Manga109 0.66%.
  - Why: Telea spreads the surrounding colours into the hole, and a smooth smear contains nothing text-like for the detector to find. On flat white bubbles the same spreading is exactly right, which is why Telea also has many clean tiles.
- **By eye, C0 and C1 leave marks on about the same share of tiles,** 47% (30/64) and 48% (41/86), against 71% (52/73, `t`/`m`; `m` alone 51/73) for C2. The score instead ranks Telea clearly below big-lama.
  - These shares are descriptive only. The hand-check shows each page at one method × mask combo, so the three methods are seen on different pages and masks, not paired.
- **The mask ranking agrees with the eye:** `t`/`m` on 25% of pixel_dil5 tiles (15/60), 59% of pixel (38/64) and 71% of box (70/99; `m` alone 69/99).

**How to read the real-page score in the report** (E1-28):
- **It answers "is the text gone?"** More exactly: does anything the detector recognizes as text remain? It does not answer "does the fill look right?". That question is measured on the synthetic set (PSNR / SSIM / LPIPS against the clean target). There, LaMa is far ahead of Telea on textured backgrounds, while all methods are near-exact on white bubbles.
- **Safe claims:**
  - Readable leftover text is rare for every method (hand-check).
  - C2 adds text-like marks, most with the box mask.
  - pixel_dil5 is the best mask for C0 and C1.
- **Not a safe claim:** "Telea removes text better than big-lama". Telea leaves less *text-like* residue, but its smooth fills are visibly wrong on lines, tone and grey (hand-check, synthetic LPIPS).
- **Per background type:** the rows in `table.csv` are descriptive only. On real text, the classifier's line_art label is mostly white regions with leftover strokes (E1-18), and screentone and dark fill sit on 2–16 pages.

**Consequence for stage 2 (H3):** with pixel_dil5, big-lama already leaves under 1% of letters on both datasets. A fine-tuned C3/C4 can barely improve the score there; a real-page gain would show up in fill artifacts, which the score doesn't measure. How H3 is tested on real pages is an open stage 2 design question (Exp. 1 plan).

**Train-page observations (gate setting, before the frozen run; E1-21, E1-22):**
- **The gate is needed:** without it, manga-ocr reads 40–70% as many letters on cleaned pages as on the originals.
- **C2's box-mask marks already showed on 20 train pages:** 100 vs. 33 of 350 regions flagged at G = 100, and the ranking held for every G from 0 to 300.
- **A sound-effect block that just missed the cutoff:** `バタ`, at 0.48 COO coverage under the 0.5 cutoff, stays on every output and counts for every method alike.

**Reproduce:**
```
# Explorer, one P100 job (~1.5 h, ~1.6 GB of PNGs per run, kept on Explorer)
bash scripts/hpc/submit.sh --gpu p100 scripts/hpc/run_real.sbatch configs/inpainting/{telea,big_lama,community_lama}.yaml
# Mac, after copying each run folder without outputs/
python -m src.experiments.inpainting.real_pages compare --runs results/inpainting/{telea,big_lama,community_lama}_real --out results/inpainting/stage1_real
# hand-check: needs each run's outputs/regions.jsonl and the ~20 PNGs that check make lists
python -m src.experiments.inpainting.real_pages check make --runs results/inpainting/{telea,big_lama,community_lama}_real
python -m src.experiments.inpainting.real_pages check score
```
The sheets, `labels.csv` and `key.json` are in `results/debug/real_pages_check/` (gitignored: the tiles are crops of licensed pages).

## 2026-12-09: background count of real text regions

**Status:** measured on every text region of the Manga109 test split (11 titles, 1,093 pages, 15,878 annotated boxes) and all of OpenMantra (214 pages, 1,592 bubbles), then hand-checked on 100 regions (user, 2026-12-09). Correction revised after the PR #18 review (2026-12-09): line_art is corrected per dataset, the area correction weights tiles by box area, and white gets a precision floor. Results in `results/inpainting/background_count/` (`summary.json`, `per_region.csv`, `corrected.json`, `hand_labels.csv`). Mac CPU. Detection ran at commit 58b6996 and is cached. The final runs (from the cache, with identical `per_region.csv`) are at commit aeb14ee; their `-dirty` flag comes only from the tracked result files being rewritten by the runs themselves. Decisions: decision log E1-16 to E1-20.

**How a region is labeled.**
- **Manga109:** one region per annotated text box. Sound effects aren't annotated as text.
- **OpenMantra:** its boxes cover the whole bubble, so the region is the union of the comic-text-detector blocks whose centre lies in the bubble box.
- **Pixels the classifier uses:** the region minus the detector's text mask dilated 3 px, minus other text boxes and sound-effect outlines.
- Regions with fewer than 256 pixels left are `too_small`, not labeled.

**Distribution of real text by background type** (share of labeled regions; classifier → corrected by the hand-check, with the 95% bootstrap interval; "at least" is the white floor explained below):

| Background | Manga109 test | OpenMantra |
|---|---|---|
| white | 87.8% → **96.7%** [94.3, 98.4], at least 85.0% | 96.0% → **96.7%** [96.0, 97.4], at least 83.9% |
| screentone | 0.9% → **1.7%** [0.8, 3.3] | 1.1% → **1.5%** [1.0, 2.2] |
| line_art | 10.6% → **0.9%** [0.0, 2.5] | 2.7% → **1.7%** [0.9, 2.4] |
| dark_fill | 0.8% → ~0.8% (no interval) | 0.1% → ~0.1% (no interval) |
| *labeled regions* | 15,338 | 1,346 |
| *too_small* | 540 (3.4%) | 217 (13.6%) |
| *undetected* (no detector block in the bubble) | — | 29 (1.8%) |

The table counts **pages** as all pages processed: 1,093 and 214. `summary.json` also gives `n_pages_with_regions` (1,036 and 209), since some pages have no text.

- **How the correction works:**
  - Each predicted label's regions are re-split by what the hand-check found for that label, P(true | predicted), then summed by true label.
  - **line_art uses each dataset's own hand labels.** The other three labels pool both datasets. They agree across datasets (white 13/13 and 12/12, screentone 12/12 and 10/11), and OpenMantra has only 1 usable dark_fill tile.
  - The interval comes from resampling the hand labels within each predicted label (10,000 replicates, seed 0).
- **Why line_art is per dataset:** its tiles differ sharply. On Manga109, 11 of 13 were really white (1 line art). On OpenMantra, 7 of 12 were really line art (3 white). Fisher's exact test: p = 0.005 for white, p = 0.011 for line art. The likely cause: Manga109 regions come from annotations, so they include text the detector missed completely, whose strokes stay in. OpenMantra regions exist only where the detector found text. Pooling them (the first version of this table, before the PR #18 review) gave white 93.7% / 97.5% and line_art 3.4% / 0.9%.
- **The white interval doesn't include the white label's own precision.** All 25 tiles predicted white were truly white, so resampling never varies that bucket. The bracket shows only the uncertainty from the other labels' errors. 25/25 still allows the white label's precision to be as low as 86.7% (Wilson 95% lower bound). With that precision and every other fraction at its estimate, white would be **85.0%** (Manga109) and **83.9%** (OpenMantra): the "at least" figures. Report white as "about 97%, at least ~84–85%". dark_fill is the same case (24/24, Wilson 86–100%) and gets no bracket at all. Tightening the white floor would take more hand-labeled tiles predicted white (100/100 would give a precision floor of ~96%).
- **By text area**, each hand tile is weighted by its box area. The truly white tiles among the line_art predictions are small: mean 5,826 px², vs. 14,568 (truly line art) and 21,355 (truly screentone). Corrected white by area is 94.3% [90.8, 97.2] on Manga109 (at least 82.8%) and 91.7% [91.3, 92.7] on OpenMantra (at least 79.6%). By area, screentone is 3.8% and 3.9%. Larger text sits on art more often.
- **If every `too_small` region were white** (they're mostly short exclamations in bubbles), the raw white share would be 88.2% (Manga109) and 96.5% (OpenMantra), close to the raw shares above.

**Hand-check** (100 regions, 25 per predicted label, half per dataset where possible; OpenMantra has only 2 dark_fill regions, so Manga109 supplied 23 of those; pages shown on the debug overlays were excluded):
- 79 / 97 agree (81%); 3 unclear. Manga109 49/61, OpenMantra 30/36.
- Per predicted label (both datasets, Wilson 95%): white 25/25 [87, 100], screentone 22/23 [79, 99], dark_fill 24/24 [86, 100], **line_art 8/25 [17, 52]**. Per dataset, line_art is 1/13 (Manga109) and 7/12 (OpenMantra). `corrected.json` stores every label's agreement per dataset.
- **Nearly every error is one systematic confusion: white text regions called line_art** (14 of the 25 line_art tiles: 11 Manga109, 3 OpenMantra; 3 more were screentone). Their features show two patterns:
  - **8 tiles sit just past the white rule:** near-white share 0.92–0.98 and edge share 0.042–0.084, against the rule's < 0.04. A few leftover strokes: dot ellipses ……, furigana, or a bubble outline in a tight box.
  - **6 tiles have heavy unmasked strokes:** near-white share 0.58–0.82 and edge share up to 0.24. The detector missed the text entirely (small or handwritten words), so its strokes fail both thresholds.

  Both are artifacts of measuring around real text, not of the art itself.
- **Lower than the train check** (66/74 = 89%, on text-free art regions). The gap is almost entirely that line_art confusion.
- **Labeled with the predicted label visible** (as in the train check), by one person. The agreement may be overstated, and the corrected shares lean toward the raw ones.

**Sensitivity** (raw shares; the runs are in `results/inpainting/background_count_{d5,m3}/`):

| Setting | Manga109 white / tone / line / dark, too_small | OpenMantra white / tone / line / dark, too_small |
|---|---|---|
| default: dilation 3, margin 0 | 87.8 / 0.9 / 10.6 / 0.8, 3.4% | 96.0 / 1.1 / 2.7 / 0.1, 13.6% |
| dilation 5 (the pipeline / E value) | 85.9 / 1.0 / 12.2 / 0.9, 12.5% | 94.9 / 1.0 / 3.6 / 0.5, 31.1% |
| margin 3 | 82.0 / 0.9 / 16.4 / 0.7, 0.1% | 94.5 / 1.0 / 4.3 / 0.2, 0.4% |

- The art shares (screentone, dark fill) barely move.
- line_art grows with the margin, because wider regions reach bubble outlines.
- Dilation 5 drops 12–31% of regions as `too_small`. That's why the default is 3.
- A ring around the box instead of its inside was tried on the debug pages and rejected: it hits bubble outlines (line_art 26–53% on pages that are nearly all bubbles).

**Why it matters for the report.**
- **About 97% of real text regions sit on white** (bubbles or plain paper), and at least ~84–85% given how few white tiles were checked. Only about 3% of regions (6–8% of text area) sit on art. Any stage 2 gain on screentone, line art or dark fill therefore touches a small share of real text. White-bubble quality decides most of what a reader sees.
- **This raises the weight of the C2 bubble-marks finding** (below). C2 leaves marks in empty bubbles, which is where almost all real text is.
- **The synthetic test split is balanced by type:** art types make up 204 of its 296 crops (69%), but only about 3% of real text regions (6–8% of text area). An "all types" average over it therefore weights art far more than real pages do. Report per type, or reweight by this distribution if one overall number is needed. Don't present the unweighted "all" as representative of real pages.
- **The art backgrounds are still worth measuring** where they occur: they are where the methods differ most (stage 1 table above).

**Caveats** (decision log index):
- The labels come from the rule-based classifier.
- One labeler, with the prediction visible.
- 25 tiles per label: the white floor is ~84–85%, and dark_fill has no interval.
- OpenMantra regions come from the detector: 1.8% of bubbles had no block.
- "White" includes text on plain white paper, not only in bubbles. It isn't the same as the synthetic white_bubble type.
- 3.4% / 13.6% of regions are too small to label.

**Reproduce** (from the repo root; the detector cache makes reruns take seconds):
```bash
python -m src.experiments.inpainting.background_count run                        # ~12 min on CPU the first time
python -m src.experiments.inpainting.background_count run --dilate 5 --suffix _d5
python -m src.experiments.inpainting.background_count run --margin 3 --suffix _m3
# the corrected shares straight from the committed hand labels (no results/debug/ needed);
# rerunning `run` clears the run folder, so copy hand_labels.csv elsewhere first
python -m src.experiments.inpainting.background_count correct --run results/inpainting/background_count \
    --labels hand_labels_copy.csv
```
To redo the hand-check from scratch:
```bash
# --blind hides the predicted label on the tiles only; labels.csv still lists it in `pred`
python -m src.data.background_check make --from-count results/inpainting/background_count --blind \
    --exclude-runs results/inpainting/background_count_debug results/inpainting/background_count_p40d3_debug \
    --out results/debug/background_count_check      # sheet + labels.csv (gitignored); fill in `true`
python -m src.data.background_check score results/debug/background_count_check/labels.csv
python -m src.experiments.inpainting.background_count correct --run results/inpainting/background_count \
    --labels results/debug/background_count_check/labels.csv
```
The two debug runs only define which pages to exclude. Recreate them with `run --debug` and `run --datasets manga109 --pages 40 --suffix _p40d3_debug`. `correct --per-dataset` (no labels after it) gives the fully pooled version.

## 2026-12-08: stage 1 on the synthetic test split (C0–C2 + white fill)

**Status:** measured on the real synthetic test split (296 crops on 276 pages, 11 test titles). Results in `results/inpainting/{white_fill,telea,big_lama,community_lama}/` and the paired bootstrap in `results/inpainting/stage1_synth/` (10,000 replicates, pages resampled within each background type). All four runs used the same GPU (Tesla P100-PCIE-12GB, Explorer job 12513245) and commit 0059b27.

LPIPS inside E (lower is better). Masks: pixel / pixel dilated 5 px / box.

| Background (n) | White fill | Telea (C0) | big-lama (C1) | community LaMa (C2) |
|---|---|---|---|---|
| white_bubble (92) | 0.362 / 0.001 / 0.000 | 0.325 / 0.001 / 0.000 | 0.435 / 0.002 / 0.001 | 0.429 / 0.054 / 0.061 |
| screentone (64) | 0.372 / 0.558 / 0.628 | 0.200 / 0.440 / 0.537 | 0.079 / 0.126 / 0.178 | 0.061 / 0.107 / 0.149 |
| line_art (102) | 0.245 / 0.411 / 0.513 | 0.187 / 0.381 / 0.491 | 0.095 / 0.169 / 0.255 | 0.089 / 0.150 / 0.229 |
| dark_fill (38) | 0.592 / 0.688 / 0.731 | 0.261 / 0.234 / 0.316 | 0.307 / 0.106 / 0.154 | 0.301 / 0.102 / 0.153 |

Background types other than white_bubble come from our classifier (see the label caveat in CLAUDE.md). C2's training data is undocumented and may include Manga109: state that caveat next to every C2 number.

**Headlines** (intervals and every metric in `stage1_synth/table.csv` and `comparisons.csv`):
- **LaMa ≫ Telea ≫ white fill on textured backgrounds** (screentone, line art, dark fill), with a dilated or box mask. LaMa (C1 and C2) beats Telea in all 48 of these comparisons (2 models × 3 types × 2 masks × 4 metrics). With the tight pixel mask it doesn't: on dark fill Telea is better on all four metrics against C1 and three of four against C2, where LaMa redraws the text (see the 2026-12-18 entry on flatness). Telea beats white fill in 23 of 24; the exception is box-mask line-art SSIM, where they tie (−0.004 [−0.015, +0.007]).
- **C2 vs. C1:** C2 is better on screentone and line art on every metric and mask (e.g. screentone, dilated mask: LPIPS −0.019 [−0.030, −0.009], MAE −3.4 [−5.5, −1.7]). On dark fill, with the dilated and box masks, they are about equal on LPIPS and MAE (dilated: LPIPS −0.004 [−0.013, +0.005], MAE −0.02 [−0.53, +0.41]), but **SSIM and PSNR disagree**: SSIM favours C1 (−0.027 [−0.038, −0.016] dilated, −0.041 [−0.059, −0.022] box), PSNR favours C2 (+0.47 [+0.10, +0.81] dB dilated, +0.76 [+0.14, +1.48] dB box). With the tight pixel mask, C2 is better on MAE, PSNR and SSIM. On white bubbles C2 is worse; see the next entry.
- **The metrics can rank two models in opposite directions:** on dark fill, SSIM prefers C1 and PSNR prefers C2, both significantly. Another concrete reason to report several metrics and not rank on one.
- **Inference mask (H4):** for LaMa, the dilated pixel mask is best overall (all types: LPIPS 0.100 for C1, 0.105 for C2, vs. 0.147 / 0.150 with a box and 0.224 / 0.216 with the tight pixel mask). Telea, which only spreads neighbouring colours, does best with the tightest mask on textures. See the entry on tight masks below.
- **Per background, the best mask depends on the background more than on the model** (added 2026-12-17 from `stage{1,2}_synth/comparisons.csv`, kind `mask`):
  - **Screentone and line art:** every method, LaMa included, scores better with the tight mask than with the dilated mask or the box (C1 by 0.048 and 0.074 LPIPS against dilated), presumably because a tight hole keeps more of the original texture inside E.
  - **White bubbles:** every method is far worse with the tight mask (C1 0.435 vs. 0.0025 dilated). The box is marginally better than the dilated mask there (significant for C0, C1, C4 and the white-fill reference; C1 −0.0013 [−0.0027, −0.0001]), because the synthetic box lies inside a uniform bubble. Real detector boxes don't: they reach outlines and art and can clip text. On real pages C1 leaves 6–7 times more text with the box than with dilation.
  - **Dark fill:** C1–C3 gain about 0.20 LPIPS from dilation, C4 0.10; Telea shows no significant change.

## 2026-12-08: a tight pixel mask makes LaMa redraw the text

**Status:** measured on the synthetic test split (stage 1). Seen in the outputs.

**What we saw.** With the undilated pixel mask, a faint halo of each glyph stays outside the hole: the rendered text is blurred and JPEG-compressed, so its soft edge extends past the crisp mask. LaMa treats that halo as structure to continue and **redraws the glyphs in grey**. On white bubbles with the pixel mask, LaMa scores worse than Telea and white fill (MAE 12.9 (C1) / 10.7 (C2) vs. 5.6 Telea and 2.6 white fill, whose error is the halo alone). Worst case `MeteoSanStrikeDesu_081_00`: C1 MAE 37.3, with every character visible again in grey; the same model with the dilated mask leaves a clean bubble. On dark fill, the tight mask also lets Telea beat LaMa (MAE 14.4 vs. 26.4 for C1).

**Why it matters for the report.**
- It's direct evidence for H4: the best inference mask depends on the model. Context-aware models like LaMa need the whole text, including its soft edge, inside the hole.
- It connects to the real pipeline: the detector's pixel mask misses edges and furigana (`docs/architecture.md` §8, failure modes of the first pipeline run), so the pipeline's default of dilating by 5 px is justified.
- It's the case C4 (training on tight text masks with leftover edges) is meant to improve in stage 2.

## 2026-12-08: community manga LaMa (C2) draws stray marks into empty bubbles

**Status:** measured on the synthetic test split (stage 1) and **confirmed by hand (2026-12-08)**: on the contact sheet of all 22 box-mask cases with LPIPS > 0.1 (`results/debug/c2_bubble_marks.png`, gitignored; input | C1 | C2), the user found visible marks or artifacts in every C2 output, while big-lama's outputs were clean. So the LPIPS > 0.1 threshold flagged no false positives in this set. Figures (2026-12-09, `results/debug/qual_grid/`, gitignored; built with `qual_grid`): `c2_bubble_marks_demo_box` (4 box-mask cases: OhWareraRettouSeitokai_032_00, MeteoSanStrikeDesu_048_00, KarappoHighschool_096_00, AppareKappore_043_00; input | target | C1 | C2).

**What we saw.** On white bubbles, with the dilated or box mask, C2 often leaves stray marks where the text was: mostly short vertical, glyph-like strokes along the old text column, in a few cases curved lines. big-lama (C1) fills the same holes with near-clean white (at most a faint grey ghost).

| White bubbles (n=92), LPIPS > 0.1 | Dilated mask | Box mask |
|---|---|---|
| C1 big-lama | 0 (max 0.047) | 0 (max 0.030) |
| C2 community LaMa | 17 (max 0.479) | 22 (max 0.419) |

**The marks are erratic across masks.** Of the 32 white bubbles flagged (LPIPS > 0.1) with either mask, only 7 are flagged with both: 15 only with the box mask, 10 only with the dilated mask. Mean LPIPS is about the same (box 0.061, dilated 0.054). So neither mask avoids them: `Nekodama_017_01` is clean with the box mask (0.029) but marked with the dilated one (0.375). A figure chosen by box-mask severity makes the dilated mask look like a fix; it isn't.

Worst box-mask case by MAE: `OhWareraRettouSeitokai_032_00`, C2 MAE 16.2 / LPIPS 0.342 vs. C1 MAE 0.38 / LPIPS 0.001. (The worst by LPIPS are `KarappoHighschool_096_00`, 0.419, box mask, and `NichijouSoup_055_00`, 0.479, dilated mask.) Group PSNR on white bubbles: C2 29.5 dB on both masks, C1 50.7 dB (dilated) and 50.2 dB (box). The LPIPS > 0.1 threshold is our choice; MAE alone is a poor flag here, since four C1 bubbles reach MAE ≈ 1.0 from an invisible uniform tint (LPIPS ≤ 0.001).

**Possible explanation (unverified):** C2 was fine-tuned on manga, where bubbles almost always contain text, so it may have learned to put text-like texture into bubble interiors. Its training data and masks are undocumented, so we can't check.

**Why it matters for the report.**
- It's a failure mode no published metric for this model shows, and a good qualitative figure (input / C1 / C2 side by side).
- It's why C2 doesn't beat C1 on LPIPS over all types with the dilated and box masks (+0.004 [−0.003, +0.012] and +0.003, not significant), despite winning on screentone and line art. On MAE, PSNR and SSIM, C2 is still better overall.
- For stage 2, it was a reason to check the white-bubble group for C5 (fine-tuned from C2); C5 wasn't run (E1-48).

**Reproduce:** the per-sample rows are in `results/inpainting/community_lama/per_sample.csv` (filter `background == white_bubble`, sort by `lpips`). The output images are under `results/inpainting/<run>/outputs/<mask>/` (gitignored; rerun `run_eval` to regenerate them). Don't commit the crops: they are derived from Manga109.

## 2026-12-08: paired intervals make n=38 enough for dark fill

**Status:** decided by the user 2026-12-08 (decision log E1-15).

Per-crop scores of two models are highly correlated (C1 vs. C2 LPIPS on dark fill, dilated mask: r = 0.95; per-crop spread 0.090, spread of the per-crop difference 0.028). Paired differences therefore have narrow intervals even on 38 crops: C2 − C1 LPIPS interval width 0.017 (unpaired it would be about 0.076), similar to screentone's 0.021 with 64 crops. A non-significant difference on dark fill means "no difference larger than about 0.01 LPIPS", not "we can't tell". If a stage 2 difference on dark fill falls below about 0.01 LPIPS, more crops (smaller native windows) would be needed.

## 2026-12-03: on screentone, a plain white fill beats Telea on MAE

**Status:** observed on fake samples, then **not confirmed on the real test split (2026-12-08)**. There, Telea beats white fill on screentone in 62–63 of 64 crops on MAE and 61–62 on SSIM, at every inference mask (group MAE 24–51 lower). The fake procedural screentone (a regular dot pattern, about 25% black) is what made white fill look good; real screentone in our crops varies in density and gradient, and sits next to line art. Keep this entry as a caution about testing metrics on fake data. Its broader points still hold on the real data: white fill is near-exact on white bubbles and the worst method on dark fill (MAE 186 with the dilated mask), so the per-background breakdown and several metrics are needed.

**What we saw.** We filled text holes on screentone crops in two ways: a correct OpenCV Telea (radius 3), and simply painting the hole white. Over 45 cases (3 dot periods × 5 text placements × 3 inference masks: pixel, pixel + 5 px, box):

| Metric | Telea better | White fill better |
|---|---|---|
| MAE (lower is better) | 1 / 45 | 44 / 45 |
| SSIM (higher is better) | 36 / 45 | 9 / 45 |

**Why.** Screentone is a regular pattern of black dots on white, about 25% black here.
- White fill gets the white 75% of pixels exactly right and misses the black dots by 255: MAE ≈ 0.25 × 255 ≈ 64.
- Telea spreads the surrounding colours inward and blurs the dots into a grey of about 190. Then every pixel is somewhat wrong: white ones by about 65, black ones by about 190. MAE ≈ 0.75 × 65 + 0.25 × 190 ≈ 96.

Pixel-error metrics (MAE, and PSNR, which comes from MSE) reward guessing the majority colour on a texture, even though the result looks wrong: a flat white patch in the middle of a dot pattern. SSIM compares local structure, so it prefers Telea's attempt at continuing the texture.

**Why it matters for the report.**
- It's a concrete reason to report several metrics (MAE/PSNR, SSIM, LPIPS) and not rank methods on pixel error alone.
- It's a reason to break results down by background type: on white bubbles, white fill and Telea are both nearly exact, so the difference only shows on textured backgrounds.
- It's a caution for reading the stage 1 tables: on screentone, a lower MAE doesn't automatically mean a better-looking fill.
- It's a side effect of the decision to score only inside the evaluation region E. That makes the differences visible instead of diluting them across the whole crop.

**Caveats.**
- The data is fake: procedural screentone from `src/data/mock_manga109.py` with simple drawn strokes standing in for text (the test helpers in `tests/test_image_metrics.py`). Real screentone varies in density, angle and gradient, and the proportions will differ.
- The comparison was "Telea vs. white fill". A second check, "Telea vs. leaving the text in", wasn't reliable either: Telea was worse than doing nothing on some box-mask samples (up to 1.55× the MAE on line art). That's another sign that pixel error on textured crops needs care.

**Reproduce** (from the repo root, local `.venv`):

```python
import random, numpy as np
from tests.test_image_metrics import _add_text
from src.data.mock_manga109 import _draw_screentone
from src.eval.image_metrics import eval_region, composite, masked_mae_psnr, masked_ssim
from src.pipeline.inpaint import TeleaInpainter
from src.pipeline.masks import dilate

wins, n = {"mae": 0, "ssim": 0}, 0
for period in (4, 6, 8):
    for seed in range(5):
        g = np.full((128, 128), 255, np.uint8)
        _draw_screentone(g, (0, 0, 128, 128), period=period)
        target = np.repeat(g[:, :, None], 3, 2)
        inp, mask_pixel, mask_box = _add_text(target, 40 + seed * 5, 15 + seed * 3, random.Random(seed))
        E = eval_region(mask_pixel, mask_box)
        for hole in (mask_pixel, dilate(mask_pixel.astype(np.uint8) * 255, 5) > 0, mask_box):
            telea = composite(TeleaInpainter(3).inpaint(inp, hole.astype(np.uint8) * 255), inp, hole)
            white = composite(np.full_like(inp, 255), inp, hole)
            n += 1
            wins["mae"] += masked_mae_psnr(telea, target, E)["mae"] < masked_mae_psnr(white, target, E)["mae"]
            wins["ssim"] += masked_ssim(telea, target, E) > masked_ssim(white, target, E)
print("Telea beats white fill:", {k: f"{v}/{n}" for k, v in wins.items()})
# Telea beats white fill: {'mae': '1/45', 'ssim': '36/45'}
```
