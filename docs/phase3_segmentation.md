# Phase 3: Segmentation & Morphological Processing

Code: `src/ovarian/segmentation/` · Experiments: `scripts/phase3_phantom_study.py`,
`scripts/phase3_real_study.py` · Results: `outputs/phase3/{phantom,real}/` (CSV, figures,
`run_log.txt`). Parameters were tuned on **tune phantoms**, reported on separate **test
phantoms**, and checked on 100 **training** images. Validation and test images were never
used.

## 1. Final pipeline (`segmentation/pipeline.py`, `configs/config.yaml → segmentation`)

```
Phase 2 segmentation variant (CLAHE 2/8x8 -> Lee 15x15), scan-sector ROI
  -> 3-class Otsu inside the sector; darkest class = anechoic candidates      threshold.py
  -> opening, disk r = 3 (no closing) -> hole filling                         morphology.py
  -> distance-transform watershed, markers = h-maxima of log(distance),
     alpha = 0.1                                                              watershed.py
  -> per-object filters: drop objects touching the sector border, drop < 30 px
  -> label image (one id per follicle/cyst) + auto-Canny edge map (display)   edges.py
```

## 2. Theory you must be able to explain

**Otsu (own implementation, `threshold.otsu_threshold`).**
- It picks t* = argmax σ_B²(t), with σ_B² = w₀w₁(μ₀ − μ₁)² = (μ_T·P(t) − m(t))² / (P(t)(1 − P(t))).
- Maximising between-class variance is the same as minimising within-class variance,
  because σ_T² = σ_W² + σ_B² is constant.
- It needs one pass over a 256-bin histogram.
- It is identical to OpenCV on 20 test images (maximum threshold difference 0).

**3-class Otsu.** Two thresholds maximise the between-class variance of three classes
(anechoic / stroma / bright walls and capsule). The *darkest* class is used.

**Erosion / dilation / opening / closing (own `erode_numpy`, `dilate_numpy`; identical to OpenCV for r = 1, 2, 3).**
- *Erosion* is the minimum over the structuring element (SE); *dilation* is the maximum.
- *Opening* (erosion → dilation) removes anything the SE does not fit into: speckle
  minima, thin bridges narrower than 2r + 1.
- *Closing* (dilation → erosion) fills gaps narrower than the SE. It is **off** here,
  because it welded touching follicles together (S2).

**Hole filling.** Draw the outer contours filled, which removes bright speckle inside a
cyst.

**Watershed.**
- Treat the image as a relief and flood it from markers; where floods from two markers
  meet, a dam is built, and the dams become object boundaries.
- Relief = −D, where D is the Euclidean distance transform of the mask. Each follicle is a
  hill whose height equals its inscribed radius; two touching follicles form two hills
  joined by a saddle at the neck.
- Markers come from the **h-maxima transform**: a peak counts only if it rises at least h
  above the saddle linking it to a higher peak (its *dynamic*). Without markers, every
  speckle minimum would become a region.

**Scale-invariant markers (own idea, `markers_relative`).**
- A fixed h cannot fit both a 5-px follicle and a 40-px cyst.
- We want: split if the neck half-width w ≤ (1 − α)·r, where r is the peak's own radius.
- In log space this ratio becomes a difference: log r − log w ≥ −log(1 − α).
- So the rule is simply **h-maxima on log D with h = −log(1 − α)**. With α = 0.1, a part
  becomes its own object if its neck is narrower than 90% of its radius, at every scale.

**Border rule.** A cyst is enclosed by tissue; dark regions open to the sector border are
background or acoustic shadow. It is applied **per object after the watershed** (§4.3).

**Canny.** Gaussian smoothing → Sobel gradient → non-maximum suppression (1-px edges) →
hysteresis (strong edges seed, connected weak edges are kept). Thresholds are set
automatically at (1 ± 0.33) × median grey level.

## 3. Phantom experiments

A second phantom layout was added for the watershed: **PCOS phantoms** with 18 follicles
(radius 4–9 px) in a peripheral ring, touching or separated by 1-px walls. A plain
threshold merges them into about 3 blobs. Twenty tune and 20 test phantoms per layout were
used, speckle strength 1.0. Metrics: pixel Dice; object F1 (one-to-one match at
IoU ≥ 0.5); merges (under-segmentation) and splits (over-segmentation); boundary F1 with
a 2-px tolerance.

| Experiment | Result (file) |
|---|---|
| **S1 threshold** | Raw-mask Dice: **3-class Otsu 0.947** > Otsu 0.905 > best adaptive (b101, C20) 0.883. Depth attenuation and the bright capsule make the 2-class threshold too high (`s1_threshold_methods.csv`) |
| **S2 morphology** | Best: **opening r = 3, closing r = 0** (object F1 0.920). Any closing merges touching follicles (F1 drops to ≤ 0.85) (`s2_morphology_grid.csv`) |
| **S3 watershed** | Distance > gradient watershed. Object F1 decreases as α grows (PCOS 0.993 at 0.05, 0.981 at 0.1, 0.871 at 0.3). The standard layout stays at 1.0. Within 0.02 of the best are α ∈ {0.05, 0.1, 0.15} (`s3_watershed.csv`, `fig_watershed_*.png`) |

**S2b: step-by-step ablation on TEST phantoms** (`s2b_pipeline_ablation_test.csv`)

| Step | Dice std / PCOS | Object F1 std / PCOS |
|---|---|---|
| threshold only | 0.957 / 0.933 | 0.314 / 0.004 (≈ 30 speckle fragments) |
| + opening r = 3 | 0.987 / 0.982 | 0.992 / 0.117 (follicles still merged) |
| + hole filling | 0.987 / 0.982 | 0.992 / 0.113 |
| **+ watershed** | 0.987 / 0.982 | **0.994 / 0.978** |
| + border rule, area filter | unchanged | unchanged (the phantom has no border artefacts; they matter on real images) |

The opening fixes isolated cysts; the watershed is what separates the touching PCOS
follicles.

**S4: does preprocessing help segmentation?** Each input was tuned separately on the tune
set, so preprocessing gets no tuning advantage. Results on TEST phantoms
(`s4_input_comparison_test.csv`, `fig_input_comparison.png`):

| Input | Dice std / PCOS | Object F1 std / PCOS | Count error PCOS |
|---|---|---|---|
| raw speckle (tuned: opening r = 4) | 0.963 / 0.936 | 0.959 / 0.897 | 2.65 |
| CLAHE only | 0.983 / 0.976 | 0.990 / 0.981 | 0.55 |
| Lee 15 only | 0.987 / 0.976 | 1.000 / 0.981 | 0.65 |
| CLAHE → Lee 7 | 0.988 / 0.982 | 0.994 / 0.986 | 0.50 |
| **CLAHE → Lee 15** | 0.987 / 0.982 | 0.994 / **0.987** | **0.45** |

- Preprocessing helps most on the hard PCOS layout: object F1 rises from 0.897 to 0.987
  and the miscount drops from 2.65 to 0.45 follicles.
- **Honest note:** once the morphology is re-tuned, the raw input is not bad on isolated
  cysts (F1 0.96), because a large opening compensates for speckle. Either step (CLAHE or
  Lee) gives most of the gain, and combining them adds little on phantoms. In Phase 2,
  *untuned* Otsu showed a much larger difference.

**S5: edges** (`s5_edges_test.csv`, `fig_edges.png`). Auto-Canny boundary F1:

| Input | Boundary F1 | Notes |
|---|---:|---|
| raw | 0.42 | recall 0.94 but precision 0.27: speckle produces false edges |
| Lee 15 only | **0.78** | |
| CLAHE → Lee 7 | 0.70 | |
| CLAHE → Lee 15 | 0.65 | precision 0.92, recall 0.51 |

CLAHE raises the median grey level, so the automatic Canny thresholds rise and weak walls
are missed. Edges are used only for display; segmentation does not depend on them.

## 4. Real training images: what the phantom could not show

### 4.1 Large cysts disappeared → object filters moved *after* the watershed
- **Problem:** with the border rule applied to whole blobs, the large cysts in
  simple_0156, simple_0169, complex_0220, complex_0185 and others were lost.
- **Cause:** on real images the dark class also contains hypoechoic tissue and shadow
  strands that **connect the cyst to the sector border**, so the whole connected blob was
  removed. Phantom follicles are always surrounded by bright stroma, so the problem never
  appeared there.
- **Fix:** watershed first, which separates the cyst's own distance hill from the
  attached strands, then remove only the objects that touch the border.

### 4.2 Fixed h → scale-invariant α
- h = 0.5 (the phantom optimum) cut irregular real cysts into straight-edged pieces
  (simple_0169, Dominant_Follicle_124).
- A first relative rule (h ∝ the largest radius *of the component*) failed differently:
  a big cyst raised h for the thin dark strand attached to it, so the strand got no
  marker and was flooded into the cyst. The joined object touched the border and was
  removed.
- The log-distance rule judges each peak against its **own** height, which fixes both
  failures.

### 4.3 Choosing α
- The phantom accepts α ∈ {0.05, 0.1, 0.15}.
- On the 100 training images, 0.05 over-splits irregular cysts (simple_0169: 5 pieces),
  and 0.15 loses 2 genuine large structures (complex_0220 cyst 6,902 → 154 px; the
  follicle in Dominant_Follicle_66, 2,033 → 144 px).
- **Final: α = 0.1.** `phase3_phantom_study.py` asserts that the config value lies in the
  phantom-admissible range.

### 4.4 Image-edge bug
OpenCV erosion treats pixels outside the image as foreground. Where the sector reaches
the image edge (the Normal screen photos), no border band was formed there, and dark
regions at the image edge survived. Fixed with `borderValue=0`.

### 4.5 Real-image statistics (`outputs/phase3/real/class_stats.csv`)
Median per image, CLAHE → Lee 15 input:

| Class | Objects | Largest object (px) |
|---|---:|---:|
| Normal | 6 | 426 |
| PCOS | 5.5 | 428 |
| Simple Cyst | 5 | 1,021 |
| Complex Cyst | 3 | 565 |
| Dominant Follicle | 4 | 1,031 |

- Simple Cyst and Dominant Follicle have the largest structures, as expected.
- With raw input, PCOS gives more and larger blobs (9 objects), because speckle fragments
  and merged follicles add up.
- No object at all is found in 1 Simple Cyst and 1 Complex Cyst image out of 100.

## 5. Failure cases and limitations (for the Discussion section)
- **The cyst fills the whole field of view** (simple_0156), or its wall coincides with the
  fan edge (simple_0107): the border rule removes it. Allowing a partial border overlap
  (≤ 25% of the outline) recovered simple_0107 but added large false regions along the
  fan edge elsewhere, so it was rejected.
- **Deep dark tissue** below the ovary (posterior acoustic shadow, Normal_13) is
  segmented as a dark object.
- **Straight watershed cuts** through one irregular follicle (Dominant_Follicle_124)
  remain at α = 0.1.
- **No ground-truth masks for real images**, so real-image quality is judged visually and
  with plausibility statistics only. The phantom has perfect shapes and therefore
  over-rewards splitting; the same phantom-to-real gap appeared in Phase 2 with the Lee
  window.
- The segmentation targets **anechoic structures only**. Solid or echogenic components of
  complex cysts (septa, debris, solid parts) are not segmented as separate classes.

## 6. Likely defense questions
1. *What does Otsu maximise and why is that the same as minimising within-class variance?*
   See §2: the total variance is fixed.
2. *Why 3-class Otsu?* The histogram has three populations (anechoic, stroma, bright
   walls/capsule). Two-class Otsu splits between stroma and bright, so the threshold is
   too high (S1).
3. *Why no closing?* Closing bridges the 1-px walls between follicles, merging them.
   Hole filling repairs cyst interiors without that side effect.
4. *What are the markers and why are they necessary?* Plain watershed puts a region at
   every regional minimum, so speckle would over-segment. h-maxima keeps only significant
   peaks.
5. *Explain α = 0.1 in one sentence.* Two touching parts are separated if the neck between
   them is narrower than 90% of their radius, whatever their size.
6. *Why is the border rule applied after the watershed?* §4.1: on real images cysts are
   joined to dark strands that reach the border; filtering whole blobs removed the cyst
   too.
7. *How do you know the segmentation works on real images without ground truth?*
   Phantom test-set metrics, visual inspection of 100 training images, and class-level
   plausibility statistics. I state this limitation openly.
