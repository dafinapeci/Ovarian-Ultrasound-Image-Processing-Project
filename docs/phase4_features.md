# Phase 4: Quantitative Geometric Feature Extraction

Code: `src/ovarian/features/geometry.py`. Scripts: `phase4_phantom_validation.py` (are the
features measured correctly?), `phase4_extract.py` (all 1,195 images, 46 ms/image) and
`phase4_analysis.py` (statistics and classifiers on **training data only**; the test split is
untouched). Results are in `outputs/phase4/`.

## 1. Features

**Object level** (one row per segmented dark structure; `regionprops` on the Phase 3 labels):

| Feature | Definition | Meaning |
|---|---|---|
| area, eq_diameter | A, √(4A/π) | size in px |
| rel_diameter | eq_diameter / eq_diameter(sector) | zoom-independent size (scanners differ; **there is no mm scale**) |
| circularity | 4πA / P², with P the **Crofton** perimeter | 1 = disk; < 1 = elongated or ragged |
| eccentricity, aspect | moment ellipse; minor/major axis | elongation |
| solidity | A / A(convex hull) | 1 = convex; lower = lobulated |
| echo_ratio | mean inside / mean of a 3–9 px tissue ring, on the *standardised* grey image | ≈ 0 for anechoic (simple cyst, follicle); higher with internal echoes |
| internal_cv | σ_in / μ_in | internal heterogeneity |

**Image level:**
- *Anatomical:* n_objects; n_small (rel_diameter < 0.10, "follicle-sized"); dark area per
  sector; the largest object's size, circularity, solidity, eccentricity, echo ratio and
  internal CV; median and CV of the relative diameters; area-weighted mean circularity;
  mean echo ratio.
- *Nuisance (acquisition, not anatomy):* padding fraction, sector fraction, sector
  brightness and contrast, raw height/width ratio. These are used **only** as a confound
  probe.

## 2. Are the features measured correctly? (`outputs/phase4/validation/`)

**V1: ideal digital disks** (true circularity = 1)

| radius (px) | chain-code perimeter | **Crofton** | polygon contour |
|---|---:|---:|---:|
| 2 | 1.557 | **1.064** | 1.557 |
| 4 | 1.156 | **1.023** | 1.156 |
| 10 | 0.979 | **0.998** | 0.979 |
| 40 | 0.920 | **1.002** | 0.920 |

- Perimeter on a pixel grid can only be *estimated*. The chain code follows the staircase
  boundary, so it overestimates P on large shapes (circularity too low) and underestimates
  it on tiny ones (circularity above 1).
- The **Cauchy–Crofton formula**, length = (π/2) × the mean width projected over all
  directions, estimates P from line-crossing counts in 4 directions and is nearly unbiased
  (within ±6% everywhere; ≤ 2.4% for r ≥ 4). **The Crofton perimeter is used.**
- Eccentricity of ideal ellipses is accurate (0.60 → 0.596, 0.92 → 0.911). A perfect
  digital circle still measures 0.04.

**V2: segmented vs. true objects on test phantoms** (489 matched objects)

| Feature | Error | Pearson r |
|---|---|---:|
| area | 4.7% (bias +0.9%) | 0.998 |
| eq_diameter | 2.3% | 0.997 |
| circularity | ±0.034 (bias −0.019) | 0.77 |
| aspect (minor/major) | ±0.043 | 0.84 |
| eccentricity | ±0.109 (bias **+0.084**) | 0.76 |
| solidity | ±0.014 | (true spread only 0.016) |
| echo_ratio | ±0.006 | 0.75 |

- **Size is reliable.** Shape features carry speckle-boundary noise.
- **Eccentricity is inflated** on near-round objects by ragged boundaries, so the aspect
  ratio is the more stable elongation measure.
- Relative errors are reported only for size; bounded features in [0, 1] get absolute
  errors, because a relative error near 0 is meaningless.

## 3. Class differences (training data, one image per scan group, n = 478)

**Kruskal–Wallis** (rank-based ANOVA, no normality assumption), with effect size
ε² = (H − k + 1)/(n − k):

| Rank | Feature | ε² | Family |
|---|---|---:|---|
| 1 | pad_frac | **0.92** | nuisance |
| 2 | aspect_hw | **0.80** | nuisance |
| 3 | sector_frac | 0.38 | nuisance |
| 4 | mean_echo_ratio | 0.31 | anatomical |
| 5 | largest_internal_cv | 0.21 | anatomical |
| 6 | largest_echo_ratio | 0.17 | anatomical |
| 7–10 | solidity, circularity, n_small, n_objects | 0.09–0.11 | anatomical |

All features are significant after Holm correction. **The three strongest are acquisition
features.**

**Clinically relevant pairs** (Mann–Whitney U, rank-biserial r, Holm-corrected; `a3_pairs.csv`):

| Pair | Same source? | Strongest features |
|---|---|---|
| PCOS vs Dominant Follicle | **yes (Borna, one scanner)** | n_objects 5 vs 3 (r = −0.46); largest rel. diameter 0.17 vs 0.23 (r = +0.43). Matches the definitions: many small follicles vs one large |
| PCOS vs Normal | yes (Borna; but Normal images are screen photos) | echo ratio 0.12 vs 0.54 (r = +0.88). Normal "dark structures" are hypoechoic tissue, not anechoic follicles; partly a photo/brightness effect |
| Dominant Follicle vs Simple Cyst | **no** (Borna vs Kaggle) | echo ratio 0.12 vs 0.31 (r = +0.65). Could be scanner gain, not anatomy |
| Simple vs Complex Cyst | yes (Kaggle) | only weak: solidity 0.89 vs 0.92, circularity 0.66 vs 0.74 (r ≈ 0.3), in the **counter-intuitive** direction. See §5 |

## 4. Classical classifiers and the confound probe (`a4_*.csv`, `a5_*.csv`, `fig_classifiers.png`)

Random forest (500 trees, balanced class weights) and logistic regression. Missing values
(images without objects) are median-imputed, with an indicator column. Five-fold
**StratifiedGroupKFold** CV on train; validation is scored on group representatives.

| Features | CV macro-F1 (RF) | Val macro-F1 (RF / LR) |
|---|---:|---:|
| anatomical | 0.51 ± 0.04 | 0.61 / 0.45 |
| **nuisance only (confound probe)** | **0.61 ± 0.05** | **0.62 / 0.60** |
| anatomical + nuisance | 0.70 ± 0.05 | 0.71 / 0.73 |

Chance is 0.20.

**Within one source** (acquisition cues mostly constant), A5:

| Source / task | Chance | Anatomical CV / Val | Nuisance CV / Val |
|---|---:|---:|---:|
| Borna: Normal / PCOS / Dominant Follicle | 0.33 | **0.75 / 0.83** | 0.62 / 0.68 |
| Kaggle: Simple vs Complex Cyst | 0.50 | 0.62 / **0.54** | 0.53 / 0.59 |

The most important anatomical features on validation (permutation importance) are the mean
echo ratio, dark-area fraction, size variability and number of objects.

## 5. Interpretation (for the Discussion section)
1. **The source predicts the class.** Image shape and padding alone give macro-F1 ≈ 0.6,
   as much as the anatomy. Each source has its own size and aspect, and the Phase 2
   letterbox turns that into black bars a CNN can see. **Phase 5 must therefore:**
   - report within-source results (Simple vs Complex; Normal/PCOS/DF);
   - compare the CNN against this nuisance-only baseline;
   - test removing the cue, e.g. a centre crop instead of letterbox padding.
2. **Within Borna, geometry works** (0.83 val macro-F1). The features follow the clinical
   picture: PCOS has more and smaller follicles, a dominant follicle is one large round
   anechoic structure, and Normal shows few anechoic structures. Normal's higher echo
   ratio is partly the screen-photo artefact.
3. **Within Kaggle, geometry does not separate Simple from Complex cysts** (val ≈ chance),
   for two reasons:
   - The Phase 3 segmentation targets *anechoic* regions, so the defining parts of a
     complex cyst (septa, solid or echogenic components) are not segmented, and its dark
     part can look regular.
   - Large cysts are missed in 22 Simple and 16 Complex images (the border-rule
     limitation). In those cases the "largest object" is another dark region, which
     explains the counter-intuitive direction.

   This is a clear opening for the CNN, which sees internal texture directly.
4. **Size is relative, not physical** (no mm calibration), so the clinical PCOS criterion
   (≥ 20 follicles of 2–9 mm) cannot be applied literally. n_small is a relative proxy.

## 6. Likely defense questions
1. *Why is circularity sometimes above 1, and how did you fix it?* The perimeter of a
   digital object is estimated; the chain code underestimates it for tiny objects. The
   Crofton perimeter is nearly unbiased (V1).
2. *Why Kruskal–Wallis and not ANOVA?* Counts and sizes are skewed with outliers.
   Kruskal–Wallis compares rank distributions and needs no normality assumption.
3. *What is ε²?* The share of rank variance explained by the class, (H − k + 1)/(n − k):
   0 means no effect, 1 means perfect separation.
4. *Why one image per scan group in the statistics?* Mirrored and shifted copies of one
   scan would count as independent observations and shrink the p-values artificially.
5. *What is the confound probe and why does it matter?* A classifier that only sees how the
   image was acquired. If it does as well as the anatomy, a high CNN accuracy could be
   explained by the source rather than the pathology.
6. *Why didn't the features separate simple from complex cysts?* See §5.3: the segmentation
   was designed for anechoic structures, and the complex-cyst components are echogenic.
