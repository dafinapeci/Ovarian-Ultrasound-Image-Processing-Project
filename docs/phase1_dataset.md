# Phase 1: Datasets, Audit and Leakage-Safe Split

Every number below comes from the scripts in `scripts/phase1_*.py`; the tables and figures
are in `outputs/phase1/`. Re-running the scripts reproduces them exactly (seed 42).

---------------------------------------------------------------------------------------
## 1. Why the original Kaggle dataset could not be used as-is

**Source:** Kaggle "Ovarian Ultrasound Image Dataset", uploader `ucimachinelearning`,
https://www.kaggle.com/datasets/ucimachinelearning/ovarian-ultrasound-image-dataset.
There are 6,876 JPEG files in 5 folders. Script: `phase1_explore.py --set kaggle_audit`,
then `phase1_audit_kaggle.py`.

### 1.1 Three-stage duplicate audit (`kaggle_audit/duplication_audit.csv`)

| Class              | Files | MD5-unique | pHash groups | **Scan groups** |
|--------------------|------:|-----------:|-------------:|----------------:|
| Normal (`healthy`) | 1,464 | 488        | 244          | **1**           |
| PCOS (`poly_cyst`) | 1,422 | 474        | 236          | **3**           |
| Simple Cyst        | 1,326 | 440        | 219          | 189             |
| Complex Cyst       | 1,368 | 456        | 227          | 187             |
| Dominant Follicle  | 1,296 | 426        | 141          | 141             |

- **Stage 1 (MD5):** the folder content was concatenated three times. Copies sit at file
  index *i*, *i+N/3* and *i+2N/3*.
- **Stage 2 (pHash):** every MD5-unique image has a mirrored twin 0–2 bits away (of 256),
  shown in `fig_phash_nn_hist.png`.
- **Stage 3 (ORB+RANSAC):** shifted, zoomed and rotated copies. `fig_orb_match.png` shows
  two Kaggle PCOS files 116 pHash bits apart that share 186 RANSAC inliers (fitted scale
  1.09, rotation −1.8°, shift −66 px). They are the same scan.
- The Normal = 1 and PCOS = 3 result does not depend on the threshold: it holds for every
  inlier threshold from 12 to 40 (`orb_threshold_sweep.csv`).

**Conclusion.** Kaggle "Normal" is one ovary and "PCOS" is three. Any split puts copies of
the same scan in both train and test, so a CNN can score close to 100% by memorising them.
These two classes, and the Dominant Follicle class, were therefore taken from the original
clinical source instead.

### 1.2 Other shortcut cues found
- Kaggle PCOS was the only class with non-256 px sizes and strong JPEG compression (14 KB vs
  about 29 KB per file).
- The cyst images carry caliper markers, "cm" text and coloured annotations (144 and 114
  images).

---------------------------------------------------------------------------------------
## 2. Project data (Option A, "hybrid", 5 classes)

| Class             | Source | Files | After grouping: images / groups | Notes |
|-------------------|--------|------:|----------------------:|-------|
| Normal            | Borna et al. 2025 | 41  | 41 / 38   | mostly phone photos of the monitor (see §4) |
| PCOS              | Borna et al. 2025 | 116 | 116 / 113 | Philips Affiniti 50, C9-4v transvaginal probe |
| Simple Cyst       | Kaggle            | 1,326 | 440 / 189 | MD5 triplicates removed |
| Complex Cyst      | Kaggle            | 1,368 | 456 / 187 | MD5 triplicates removed |
| Dominant Follicle | Borna et al. 2025 | 144 | 142 / 141 | 2 byte-identical files in the release |

**Borna et al. (2025):** 301 transvaginal images, one per patient, Fatemieh Hospital,
Hamedan, 2023–2024. https://github.com/HananSaadat/ovarian_ultrasound_dataset, license
**CC BY 4.0** (repository README); cite the paper. The paper states 1024×1024 images, but
the released files are mostly 513×728 (PCO, Dominant Follicle) or about 1024×758 (Normal).
This difference must be reported.

---------------------------------------------------------------------------------------
## 3. Grouping and split (`phase1_split.py`, `src/ovarian/data/grouping.py`)

1. **MD5** (`collapse_exact_duplicates`): 2,995 files → 1,195 unique images. No identical
   file carries two labels.
2. **pHash** (`dedup.phash_bits`): link pairs with Hamming distance ≤ 10 bits.
3. **ORB + RANSAC** (`dedup.orb_inlier_matrix`): link same-class pairs with ≥ 20 inliers.
4. **Group** = connected component of all links → **668 groups**, 0 cross-class.
5. **StratifiedGroupKFold** twice (`split.stratified_group_split`): about 70/15/15 % by
   groups, preserving class ratios.

| Class             | Train img (grp) | Val img (grp) | Test img (grp) |
|-------------------|------:|------:|------:|
| Normal            | 29 (27)   | 6 (6)   | 6 (5)   |
| PCOS              | 83 (81)   | 16 (16) | 17 (16) |
| Simple Cyst       | 314 (135) | 64 (27) | 62 (27) |
| Complex Cyst      | 326 (134) | 66 (27) | 64 (26) |
| Dominant Follicle | 101 (101) | 20 (20) | 21 (20) |
| **Total**         | **853 (478)** | **172 (96)** | **170 (94)** |

**Leakage verification** (`split_meta.json`):
- (a) no group spans two splits (assertion);
- (b) no file content (MD5) in two splits (assertion);
- (c) closest val→train pair is 52 bits apart and closest test→train pair 64 bits, far
  above the 10-bit link threshold;
- (d) strongest val→train ORB match has 18 inliers and test→train 19, below the 20-inlier
  link threshold.

`group_rep` marks one image per group. In Phase 5, **val/test metrics are computed on
representatives** so that a scan seen through mirrored copies is counted once. Training
uses every image, since extra views act as augmentation.

---------------------------------------------------------------------------------------
## 4. Known confounds (state these in Discussion / Limitations)

| Confound | Classes affected | Mitigation |
|---|---|---|
| Different source/scanner per class | cysts (Kaggle) vs. Normal/PCOS/DF (Borna) | grayscale + fixed-size resize; ROI crop in Phase 3 |
| Normal = photos of a screen (blue tint, moiré, bright) | Normal | grayscale conversion; report per-class results |
| Resolution / aspect ratio differ per source | all | identical resize with letterbox padding (Phase 2) |
| Annotations (calipers, text) | mostly cysts | ROI crop / masking (Phase 3) |
| Very small classes (Normal test = 5 groups) | Normal | class weights; repeated group-k-fold CV in Phase 5; report confidence intervals |

**PCOS vs Dominant Follicle** come from the same scanner, layout and image size. Their mutual
confusion is the cleanest "anatomy-only" measurement in the project.

---------------------------------------------------------------------------------------
## 5. Defense notes: why these choices

**Why not a random image-level split?** If near-copies exist, a random split places them on
both sides. The model is then tested on images it has effectively seen, and accuracy
measures memorisation. Guideline §6 asks for exactly this explanation.

**pHash, intuition.** Downscaling to 64×64 (area interpolation) is a low-pass filter. The
2-D DCT, F(u,v) = Σ_x Σ_y f(x,y) cos[π(2x+1)u/2N] cos[π(2y+1)v/2N], concentrates the coarse
structure in the top-left (low-frequency) coefficients. Thresholding the 16×16 block at its
median gives 256 bits, half 1 and half 0. JPEG noise or a brightness change barely moves
low frequencies, so few bits flip; unrelated images differ in about 50% (128) of the bits.
**Threshold 10:** the twins measured 0–2 bits, and the group count is flat from 4 to 12
bits.

**Why pHash alone is not enough.** The DCT basis is tied to pixel positions, so a 66-pixel
shift changes most low-frequency coefficients. Fig 1.6 shows the same scan at 76 bits.

**ORB.** FAST corners (a pixel differs from a contiguous arc of its 16-pixel circle) with an
orientation from the intensity centroid. The rBRIEF descriptor is 256 binary intensity
comparisons, matched by Hamming distance.

**Lowe's ratio test (0.75).** Keep a match only if the best candidate is clearly better than
the second best (d₁ < 0.75·d₂). This rejects ambiguous matches in repetitive speckle.

**RANSAC similarity (4 DOF).** Repeatedly fit x′ = sR x + t to 2 random matches and count
matches that land within 4 px (inliers); keep the best model. Augmentations are shifts,
zooms and small rotations, which are exactly a similarity transform. Random matches between
unrelated images do not agree on one transform.

**Threshold 20 inliers.** Visual check (NCC of aligned pixels): pairs with 12–19 inliers
were mostly *different* patients linked through identical scanner graphics (NCC ≤ 0.25).
Pairs with ≥ 20 inliers were the same patient (same cyst with/without calipers, or the same
LMP date on left and right ovary). At 12, chaining merged 62% of Complex Cyst into one
group; at 20 the largest group has 4 images.

**Over-linking vs under-linking.** Linking two different scans by mistake only costs a
little balance in the split. Missing a true duplicate causes leakage. So thresholds lean
conservative, and the remaining risk is quantified by checks (c) and (d).

**StratifiedGroupKFold.** It assigns whole groups to folds, greedily balancing the class
histogram of each fold. With K=7 one fold is ≈ 14.3% (test); K=6 on the rest gives val
≈ 14.3%.

**Limitation.** Without patient IDs for the Kaggle cysts, two *different-looking* images of
the same patient (e.g. another day) cannot be detected. Grouping is therefore by
scan/session, not guaranteed per patient. Borna data is one image per patient by design.
