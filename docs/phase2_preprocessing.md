# Phase 2: Preprocessing (Point Operations & Spatial Filtering)

Code: `src/ovarian/preprocessing/` · Experiments: `scripts/phase2_phantom_study.py`,
`scripts/phase2_real_study.py` · Results: `outputs/phase2/{phantom,real}/` (CSV + figures +
`run_log.txt`). All tuning uses synthetic phantoms or **training** images only; no
validation or test image was looked at.

## 1. Final pipeline (frozen in `configs/config.yaml → preprocess`)

```
raw image ─► standardize ─────────────────► CLAHE ──────────► Lee filter ─► mask outside sector
            grey (BT.601), inpaint coloured   clip 2.0, 8×8     7×7 (CNN input)
            overlays (Telea), letterbox 256,                     15×15 (segmentation masks)
            sector mask
```
`pipeline.preprocess(img, params_from_config(cfg))` returns every stage and takes about
26 ms per image (CPU).

| Step | Module / function | Type of operation |
|---|---|---|
| Grey conversion | `standardize.to_gray` | point op (weighted sum of channels) |
| Overlay removal | `standardize.remove_color_annotations` | mask + inpainting |
| Letterbox resize | `standardize.letterbox` | geometric + area-averaging low-pass |
| Scan-sector mask | `standardize.sector_mask` | threshold + morphology (closing, largest component) |
| CLAHE | `point_ops.clahe_cv` (own `clahe_numpy` is identical) | adaptive point op |
| Lee filter | `speckle_filters.lee` (own implementation) | adaptive spatial filter |

## 2. Theory you must be able to explain

**Speckle model.** g = f·n, with E[n] = 1 and Var[n] = C_u². Fully developed speckle
has a Rayleigh envelope with C_u ≈ 0.52; the phantom measures 0.52. Noise is
multiplicative, so σ_g = C_u·f: bright tissue is noisier than dark tissue. A fixed linear
kernel therefore either leaves speckle in bright areas or blurs every edge.

**Lee filter.** f̂ = μ + W(g − μ), W = 1 − C_u²/C_i², C_i² = σ²/μ² in the local window.
- *Homogeneous region:* C_i² ≈ C_u², so W ≈ 0 and the output is the local mean (smoothing).
- *Edge:* C_i² ≫ C_u², so W ≈ 1 and the pixel is kept.
- C_u² is estimated per image as the **median** C_i² over tissue windows, since most
  windows are homogeneous.
- Local mean and variance come from two box filters, E[g²] − E[g]², at O(1) cost per pixel.

**Frost filter.** Weighted mean with kernel exp(−K·C_i²·|r|) and K = damping/C_u². The
kernel is wide in flat areas and collapses onto the centre pixel at edges.

**Bilateral filter.** The weight is a spatial Gaussian times a grey-level Gaussian, so
pixels across an edge (large grey difference) get almost no weight.

**Median filter.** An order statistic: it removes outliers and keeps step edges, but
rounds corners and erases structures smaller than half the window.

**NLM.** Averages pixels whose surrounding 7×7 *patches* are similar. It is slow, and
speckle patches are all different, so it smooths poorly here.

**CLAHE.** Per-tile histogram equalisation, T_k(r) = 255·CDF_k(r).
- The histogram is **clipped** at limit = clip × tile_area / 256 before the CDF is taken.
  The slope of T equals the histogram height, so clipping bounds how much noise can be
  amplified in flat regions.
- The excess is redistributed evenly over all bins.
- Mappings of the 4 nearest tile centres are blended **bilinearly**, which avoids block
  edges between tiles.
- `clahe_numpy` reproduces OpenCV bit for bit (max difference 0 over 300 real-image runs,
  R3).
- *Quirk:* with 16×16 tiles on 256 px the tile area is 256, so the integer limit makes
  clip 1.0 and 1.5 identical.

**Global HE.** One CDF mapping for the whole image, which gives a flat histogram.

## 3. Why a synthetic phantom?

PSNR, SSIM and EPI need a noise-free reference, which real ultrasound does not have.
`phantom.py` builds an ovary with:
- stroma and a bright capsule;
- 4–12 anechoic follicles/cysts and one **septated** cyst (a hard case for Phase 3
  watershed);
- bright specks;
- **depth attenuation** gain·e^(−1.05·y/H), the darkening with depth that TGC only partly
  corrects.

Speckle is a Gaussian-filtered complex field (σ_lateral 2 px, σ_axial 1 px). Its magnitude
is normalised to mean 1 and multiplied onto the image. Twenty phantoms are used, at
strength 0.6 and 1.0. The cyst masks also serve as ground truth for Phase 3.

## 4. Results

### E1: speckle filters on phantoms (strength 1.0, mean of 20; `e1_*.csv`, `fig_phantom_filter_metrics.png`)
Selection criterion **Q = SSIM × EPI**. SSIM alone rewarded a Gaussian blur that
destroys edges, and EPI alone rewards doing nothing.

| Filter (best setting) | PSNR dB | SSIM | EPI | Q | ms/img |
|---|---:|---:|---:|---:|---:|
| none | 20.08 | 0.250 | 0.284 | 0.071 | 0 |
| Gaussian σ 0.8 | 22.50 | 0.357 | 0.196 | 0.070 | 0.2 |
| Median 7 | 25.64 | 0.601 | 0.172 | 0.103 | 1.9 |
| Bilateral d 11, σc 80 | 26.75 | 0.685 | 0.352 | 0.241 | 1.9 |
| **Lee 17** | **28.52** | **0.809** | **0.479** | **0.388** | 1.3 |
| Lee 7 (pipeline) | 25.87 | 0.601 | 0.460 | 0.277 | 1.4 |
| Frost 9, damping 0.5 | 26.28 | 0.638 | 0.450 | 0.287 | 52 |
| NLM h 20 | 24.09 | 0.625 | 0.311 | 0.193 | 93 |

- Lee wins every metric.
- The Lee window optimum is bracketed: Q peaks at 15–17 and drops at 21–25; EPI peaks at
  13–15.
- The parameter grids span from too weak to too strong. The first grid ended too early
  for NLM and Lee and was extended.

### E2: order of operations (phantom; `e2_order.csv`)
CLAHE 2/8×8 was used to compare orders.

| Lee 7×7 | CNR | stroma CV | depth non-uniformity | Otsu Dice |
|---|---:|---:|---:|---:|
| raw | 1.70 | 0.556 | 0.182 | 0.436 |
| filter only | 3.30 | 0.301 | 0.189 | 0.589 |
| filter → CLAHE | 2.80 | 0.349 | 0.124 | 0.527 |
| **CLAHE → filter** | **4.05** | **0.238** | **0.103** | **0.884** |
| global HE → filter | 4.95 | 0.191 | 0.115 | 0.962 |

With Lee 17 the ranking is the same: CLAHE → filter reaches Dice 0.977, against 0.791 for
filter → CLAHE.

**Why CLAHE first:** CLAHE flattens the depth attenuation and stretches contrast, but
amplifies speckle. The *adaptive* Lee filter then re-estimates C_u² on the enhanced image
and removes the amplified speckle. In the other order nothing cleans up the noise that
CLAHE amplifies last.

### E3 / R2: CLAHE strength
- **Phantom:** Otsu Dice reaches a plateau at clip ≥ 2 (`fig_phantom_clahe_tradeoff.png`).
- **Real training images** (100, after Lee 7; `r2_point_ops.csv`): CNR is highest at
  clip 1–2 and *falls* for larger clips, while depth flattening keeps improving.
- **Chosen: clip 2.0, 8×8.** It is the smallest clip on the phantom plateau, within 1% of
  the best real CNR, and the standard literature setting.
- Real-image CNR is computed on fixed regions in 41 of 100 images (those with a clear dark
  structure).

### R1: filters on real images (`r1_filters.csv`)

| Filter | SSI (lower = smoother) | ms per image |
|---|---:|---:|
| Lee | **0.887** | 1.8 |
| Bilateral | 0.892 | 2.7 |
| Gaussian | 0.932 | 0.2 |
| Frost | 0.943 | 69 |
| Median | 0.958 | 2.3 |
| NLM | 0.974 | 122 |

The ranking is consistent with the phantom.

### Lee window: phantom-to-real gap (`fig_real_lee_window.png`, `fig_real_profile.png`)
- **15×15 over-smooths real images.** It erases echotexture, deforms small PCOS
  follicles, removes small dark spots and creates halos.
- **The cause is texture, not grain size.** The phantom stroma is perfectly flat, so more
  smoothing always scores better there. Measured speckle grains are *larger* on real
  images (autocorrelation FWHM ≈ 5.2×3.4 px vs 4.1×2.1 px), so grain size is not the
  reason. Real tissue has texture at the scale of the window, and the median-based C_u²
  estimate treats it as noise.
- **Decision:** Lee **7×7** for the CNN input (EPI 0.460, 95% of the best) and Lee
  **15×15** only for computing *segmentation masks*. Segmentation wants piecewise-constant
  regions; classification may need texture. Phase 5 tests 7 vs 15 as an ablation.
- The profile plot shows Gaussian blur widening the follicle walls by 3–5 px, while Lee
  and median keep them steep.

### R4: global HE vs CLAHE, an honest disagreement (`r4_anechoic_fidelity*.csv`, `fig_real_histograms.png`)
- **HE scores higher** on CNR, both on the phantom (Dice 0.962 vs 0.884) and on real
  images (CNR 3.04 vs 2.79).
- **But HE doubles cyst-interior brightness** (34 → 70; Simple Cyst 36 → 95) and raises
  cyst/tissue brightness from 0.28 to 0.36. CLAHE lowers it to 0.25.
- **So HE makes anechoic cysts look echogenic**, and internal echoes are exactly what
  separate simple from complex cysts. HE also saturates bright walls and leaves gaps in
  the histogram.
- **Decision:** keep CLAHE (it preserves this diagnostic property and is the method in the
  proposal) and run **HE as a Phase 5 ablation**, so classification accuracy decides.

## 5. Limitations
- The phantom is simpler than real tissue: no texture, no shadowing, no posterior
  enhancement, purely multiplicative speckle without log compression. This explains the
  window gap above.
- Real-image metrics are no-reference proxies. CNR regions come from an automatic Otsu
  step and exist for only 41 of 100 images.
- White annotations (text, calipers) are not removed; only coloured ones are inpainted.
  Most Borna Normal images are screen photos with a colour tint and are therefore left
  un-inpainted by the 2% rule.

## 6. Likely defense questions
1. *Why is Lee better than Gaussian on ultrasound?* The noise is multiplicative and edges
   have high local CV. Lee measures that and switches off smoothing at edges; a Gaussian
   cannot tell an edge from noise.
2. *What does the CLAHE clip limit do mathematically?* It caps the histogram height, which
   caps the slope of the mapping, which caps noise amplification.
3. *Why bilinear interpolation in CLAHE?* Without it each tile has its own mapping, and
   visible block borders appear.
4. *Why CLAHE before filtering, against common practice?* See E2: the adaptive filter
   cleans up the speckle CLAHE amplifies; the reverse order leaves amplified noise.
5. *Your CNR says HE is better; why not use it?* See R4: CNR rewards stretching all levels
   apart, but HE makes anechoic cysts look echogenic. It is kept as an ablation.
6. *How did you avoid tuning on the test set?* Phantoms and 100 training-group
   representatives only.
7. *Why not take the phantom-optimal Lee window?* The phantom has no echotexture, and the
   visual check plus profile showed over-smoothing on real images.
