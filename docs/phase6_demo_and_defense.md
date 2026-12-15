# Phase 6: Robustness Test, Live Demo, Report, Slides and Defense

Files:
- **Report:** `report/report.md` (source) → `report/build_report.py` → `report/report.docx` → `report/export_pdf.ps1` → `report/report.pdf`.
- **Slides:** `report/build_slides.py` → `report/slides.pptx`, with speaker notes on every slide.
- **Demo:** `scripts/demo.py` (terminal) and `scripts/demo_gui.py` (window, same pipeline and numbers).
- **Robustness test:** `scripts/phase6_robustness.py` → `outputs/phase6/robustness/`.

## 1. Robustness test (challenging cases, guideline §8)

Each of the 94 test scans is degraded **before** any processing and then predicted by the trained Phase 5 seed ensembles, with no retraining.

- **Degradations** (`src/ovarian/preprocessing/perturb.py`, levels fixed before the run):

| Degradation | Model | Moderate | Severe |
|---|---|---|---|
| speckle | multiplicative Gamma noise, L looks | L = 4 | L = 1.5 |
| blur | Gaussian σ (px, 256 grid) | 1.5 | 3 |
| low contrast | I' = m + c (I − m) | c = 0.5 | c = 0.25 |
| depth attenuation | I · e^(−k y/H) | k = 1 | k = 2 |
| low resolution | down-sample by f and back | f = 0.5 | f = 0.25 |

- **Sanity check:** the clean condition reproduces the Phase 5 probabilities exactly (assertion in the script).

| Macro-F1 (ensemble) | ResNet A_raw | ResNet B_pre | SmallCNN A_raw | SmallCNN B_pre |
|---|---:|---:|---:|---:|
| clean | 0.823 | 0.785 | 0.779 | 0.696 |
| mean of 10 degraded | 0.688 | **0.778** | 0.545 | **0.616** |
| mean drop vs clean | −0.135 | **−0.007** | −0.234 | −0.080 |
| low contrast, severe | 0.459 | **0.784** (p < 0.001) | 0.332 | **0.491** (p = 0.006) |
| blur, severe | 0.520 | **0.630** | 0.384 | **0.472** |

- **ResNet-18:** B_pre beats A_raw in **10 of 10** conditions.
  - The difference is individually significant for low contrast: severe p < 0.001; for moderate the CI excludes 0.
  - In the other conditions each CI includes 0, but the direction is always the same.
- **SmallCNN:** B_pre beats A_raw in 7 of 10 conditions, and is worse under extra speckle.
- **B_seg** is hurt by severe depth attenuation: the Otsu mask changes when deep tissue darkens.
- **Message:** preprocessing does not raise accuracy on clean scans, but it makes the network robust to acquisition changes. CLAHE re-equalises contrast and depth, and Lee absorbs extra speckle.

## 2a. Live demo with the GUI (about 3 minutes, used in the presentation)

`.venv\Scripts\python scripts\demo_gui.py` opens on test scan 32 (PCO_4, 11 segmented structures).
1. **Step by step**, Right arrow through the 10 stages. Checked values: A_raw PCOS 0.82, B_pre PCOS 0.97.
2. Move the CLAHE clip slider (e.g. 5) and the watershed α slider (e.g. 0.3): every stage updates; "Reset to frozen values".
3. Choose test scan 30, challenging case low_contrast, severe: A_raw **Normal 0.37**, B_pre **PCOS 0.58**.
4. Terminal, same numbers: `.venv\Scripts\python simple_version\demo.py robust --test 30 --damage low_contrast --level severe`
   (or `scripts\demo.py --test 30 --perturb low_contrast --level severe`).

If Windows Smart App Control blocks torchvision, the demo still runs through `src/ovarian/models/tv_compat.py`
(see README); it was checked to reproduce all stored test predictions.

## 2b. Live demo run-sheet, terminal version (about 3 minutes)

Run from the project folder in PowerShell. Test the commands on the presentation laptop the day before: the first run loads PyTorch and takes about 10 s.

1. `.venv\Scripts\python scripts\demo.py --list` shows the test scans (0–93) with their true class.
2. `.venv\Scripts\python scripts\demo.py --test 30` (PCOS_25, correctly classified by both A and B). Walk through panels (a)–(j):
   - (b) grey + inpainting + letterbox;
   - (c) CLAHE: the tissue gets brighter and more even;
   - (d) Lee filter: speckle smoothed, walls kept;
   - (e) 3-class Otsu mask after opening and hole filling;
   - (f) watershed labels;
   - (g, h) Grad-CAM for A and B;
   - (i) probabilities;
   - (j) features and timing per stage.
3. `.venv\Scripts\python scripts\demo.py --test 30 --perturb low_contrast --level severe`. Checked: A_raw flips from PCOS (0.79) to **Normal (0.37)**, while B_pre stays **PCOS (0.58)**, because CLAHE restores the contrast. This shows the robustness result live. Other test scans where severe low contrast flips A but not B: 22, 24, 31, 35, 39, 41–45, 47.
4. `.venv\Scripts\python scripts\demo.py --random` shows an unprepared example. Be ready to explain an error honestly; Normal → PCOS is the typical one.
5. **Code tour** (open in the editor; know where each function is):
   - `src/ovarian/preprocessing/speckle_filters.py` → `lee()`: box-filter mean and variance, C_i², W = 1 − C_u²/C_i².
   - `src/ovarian/preprocessing/point_ops.py` → `clahe_numpy()`: tile histograms, clip and redistribute, CDF, bilinear blend.
   - `src/ovarian/segmentation/threshold.py` → `otsu_threshold()`: argmax of σ_B².
   - `src/ovarian/segmentation/watershed.py` → `markers_relative()`: h-maxima on log D.
   - `src/ovarian/models/train.py` → `train_run()`: weighted cross-entropy, validation-based checkpoint.

**Safety net:** if the laptop fails, `outputs/demo/*.png` holds pre-generated demo figures. The guidelines require a *live* demo, so use them only as a fallback.

## 3. Talk plan (10 min + demo)

| Time | Slides | Content |
|---|---|---|
| 0:00–0:45 | 1–2 | problem, 5 classes, hypothesis |
| 0:45–1:30 | 3 | related work and the gap (no raw baseline, suspicious 99%) |
| 1:30–3:00 | 4–5 | dataset audit (1 and 3 scans) and leakage-safe split |
| 3:00–3:30 | 6 | pipeline |
| 3:30–5:00 | 7–8 | CLAHE + Lee (phantoms), Otsu + morphology + watershed |
| 5:00–5:40 | 9 | features and confound probe |
| 5:40–8:00 | 10–13 | CNN design, main result, why, robustness |
| 8:00–11:00 | 14 | live demo + code tour |
| 11:00–12:00 | 15–16 | limitations, learning, conclusion |

## 4. Question bank (whole project)

The per-phase notes (`docs/phase1…5`) contain more questions. These are the ones most likely in a 5-minute Q&A.

**Theory**
1. *Why is speckle multiplicative, and what does that imply?* It comes from coherent interference of sub-resolution scatterers, so its amplitude scales with the echo strength: σ ∝ signal. A fixed linear filter cannot treat bright and dark regions correctly; an adaptive one (Lee) can.
2. *Derive the Lee weight.* It is the minimum mean square error (MMSE) linear estimator f̂ = μ + W(g − μ), with W = Var(f)/Var(g). Var(f) = Var(g) − μ²C_u², which gives W = 1 − C_u²/C_i².
3. *What does the CLAHE clip limit control?* The maximum slope of the mapping, i.e. the contrast gain, and therefore the noise amplification. The bilinear blending of tile mappings avoids block artefacts.
4. *What does Otsu maximise?* The between-class variance σ_B² = w₀w₁(μ₀ − μ₁)². Since the total variance is fixed, this is the same as minimising the within-class variance.
5. *Opening vs closing?* An opening (erosion → dilation) removes things smaller than the structuring element. A closing (dilation → erosion) fills gaps smaller than it. I use an opening, and no closing, because closing merges touching follicles.
6. *Why markers in the watershed? What is α?* Without markers, every regional minimum becomes a region (over-segmentation). With h-maxima on log D and h = −log(1 − α), a neck narrower than 90% of the part's radius splits it, at every scale.
7. *Grad-CAM in one sentence?* Weight the last convolutional feature maps by the spatially averaged gradient of the class score, sum them, apply ReLU, and upsample.

**Data and evaluation**
8. *How do you know there is no leakage?* Groups are linked by MD5, pHash and ORB + RANSAC, and whole groups are split. Assertions check that no group or file is in two splits; the closest test–train pair is 64 bits apart and the strongest ORB match has 19 inliers, both below the link thresholds.
9. *Why macro-F1?* With 5 Normal vs 27 Simple Cyst test scans, accuracy is dominated by the large classes; macro-F1 weights every class equally.
10. *Why McNemar?* The two models are evaluated on the same scans (paired data). It is an exact binomial test on the discordant pairs.
11. *Your hypothesis failed. Is that bad?* The experiment is valid and the answer is informative: no accuracy gain on clean scans, but clearly more robustness. Reporting this honestly is required by the guidelines (no fabricated results).
12. *Did you tune anything on the test set?* No. Phantoms and training images were used for Phases 2–4, validation for Phase 5. The SmallCNN min-epochs change was decided on validation curves only and applied to all runs. The robustness levels were fixed before running.
13. *Is the robustness result just synthetic?* Yes, the degradations are synthetic, and this is stated. They imitate real acquisition problems (gain, TGC, resolution) and show *relative* robustness.
14. *Why is Normal recall low?* Only 27 training scans; the images are screen photos; and Normal ovaries with some follicles look like PCOS.

**Implementation**
15. *What is your own code and what is external?* External: NumPy, OpenCV, scikit-image, SciPy, scikit-learn, PyTorch/torchvision, and the ImageNet weights. Mine: everything in `src/ovarian/` and `scripts/` (Report §1.5). CLAHE and Otsu were re-implemented and checked bit-exact against OpenCV.
16. *How long does one image take?* About 45 ms preprocessing, 70 ms segmentation, 25 ms features, and about 0.9 s for 3 ResNet-18 seeds with Grad-CAM on CPU.
17. *How would you deploy it?* Package the standardisation + CLAHE + Lee + ResNet-18 B_pre model, since it is the most robust, with Grad-CAM shown to the clinician. It needs validation on external data before any clinical use.

## 5. Before submission: checklist
- [ ] Fill in the cover page: surname, student ID, instructor, date (`report/report.md` front matter, or directly in Word).
- [ ] Check the `[TO VERIFY]` notes in §2.1: Rousanuzzaman 2024 and Usha & Sandya 2013 could not be read online; the Gupta & Fatima dataset is unknown.
- [ ] Fill in `[accessed: DATE]` in the references, the Kaggle license, and `[VERIFY]` for the IDE.
- [ ] Write the assistance-tools statement in §8 according to the course policy, and personalise the learning outcomes.
- [ ] Rebuild: `.venv\Scripts\python report\build_report.py`, then `powershell -ExecutionPolicy Bypass -File report\export_pdf.ps1`.
- [ ] Slides: replace [SURNAME]/[STUDENT ID] and [personalise], and rehearse with the speaker notes.
- [x] Project under git (first commit tagged `v0.9-draft`). After your final edits and rebuild: `git add -A`, `git commit -m "Final submission"`, `git tag -a v1.0-submission -m "Submitted version"`, and write the tag and commit hash in the report (guideline §13).
