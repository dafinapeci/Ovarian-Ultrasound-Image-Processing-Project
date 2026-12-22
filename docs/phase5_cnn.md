# Phase 5: CNN Classification, Experiment A (raw) vs Experiment B (preprocessed)

Code: `src/ovarian/models/` (`data.py` inputs, `nets.py` networks, `train.py` training loop,
`evaluate.py` metrics, paired tests and Grad-CAM). Scripts: `phase5_cache.py`,
`phase5_train.py`, `phase5_evaluate.py`, `phase5_gradcam.py`. Settings:
`configs/config.yaml` → `phase5`. Results: `outputs/phase5/` (`eval/`, `gradcam/`,
`runs/<run>/`, `train_log.txt`).

**Hypothesis under test:** traditional preprocessing (CLAHE + Lee speckle filter) and
segmentation improve a multi-class CNN compared with raw images.

## 1. Experimental design

### 1.1 Data (from Phase 1, unchanged)
| Split | Images | Scan groups (= representatives) | Normal | PCOS | Simple | Complex | Dom. follicle |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 853 | 478 | 27 | 81 | 135 | 134 | 101 |
| val | 172 | 96 | 6 | 16 | 27 | 27 | 20 |
| test | 170 | 94 | 5 | 16 | 27 | 26 | 20 |

- Training uses all 853 training images. Validation and test metrics use **one
  representative per scan group**, so mirrored or shifted copies of a scan count once.
- Groups never cross splits (Phase 1 leakage check), so no test scan or copy of it is seen
  in training.
- The test set was used **once**, by `phase5_evaluate.py`, after all training was
  finished. Every choice (checkpoint, early stopping, hyper-parameters) used validation only.

### 1.2 Input variants (all 256×256 cached, resized to 224×224, 3 channels)
| Variant | Channels | Role |
|---|---|---|
| **A_raw** | grey, letterbox; annotations **not** removed | Experiment A |
| **B_pre** | Phase 2 pipeline: overlay inpainting → CLAHE (clip 2.0, 8×8) → Lee 7×7, outside sector = 0 | Experiment B, main |
| **B_seg** | [B_pre, B_pre, Phase 3 segmentation mask] | Experiment B + segmentation |
| B_crop | B_pre, but centre crop instead of letterbox (no padding bars) | confound control |
| B_he | global histogram equalisation instead of CLAHE | ablation |
| B_lee15 | Lee 15×15 instead of 7×7 | ablation (stronger smoothing) |

See `outputs/phase5/fig_input_variants.png`.

### 1.3 Networks
- **ResNet-18:** torchvision, ImageNet weights (IMAGENET1K_V1), final layer replaced by
  5 outputs, all layers fine-tuned. External pretrained model, disclosed in the report.
- **SmallCNN:** own design, trained from scratch, 0.4 M parameters. A 5×5 stride-2 stem,
  then four Conv3×3–BatchNorm–ReLU–MaxPool blocks (32, 64, 128, 256 channels), global
  average pooling, dropout 0.3 and a linear layer. It shows what the data alone supports
  without ImageNet features.

### 1.4 Training (identical for A and B)
- **Loss:** cross-entropy with class weights w_k = N / (K·n_k), so the 27 Normal training
  images matter as much as the 135 simple cysts.
- **Optimiser:** AdamW with cosine learning-rate decay. ResNet: lr 3e-4, ≤ 20 epochs,
  patience 6. SmallCNN: lr 1e-3, ≤ 35 epochs, patience 8, **min_epochs 15**.
- **Augmentation** (training only, geometry and intensity): horizontal flip, rotation ±10°,
  shift ±5 %, scale 0.9–1.1, brightness and contrast ±10 %. The mask channel of B_seg only
  follows the geometric transforms.
- **Checkpoint:** the epoch with the best validation macro-F1.
- **Seeds:** 42, 43, 44, i.e. 3 runs per (network, variant). 27 runs in total on CPU,
  about 5 h (4.9 h for the final runs).
- **Reproducibility:** retraining the SmallCNN seed-42 runs gave identical validation scores
  and best epochs (A_raw 0.841 at epoch 29, B_pre 0.782 at 16, B_seg 0.806 at 16), so the
  pipeline is deterministic.

**Protocol change (documented, decided on validation data only):** in the first queue,
SmallCNN validation macro-F1 jumped between epochs (for example 0.71 → 0.46 → 0.71 → 0.60 →
0.83). With about 96 validation scans, one or two flipped predictions move macro-F1 by
about 0.1. As a result, 3 of 9 SmallCNN runs stopped at epoch 10–12 after a lucky epoch 2–4.

- I added `min_epochs = 15` (no early stop before epoch 15) and retrained **all** 9
  SmallCNN runs.
- The old runs are kept in `outputs/phase5/archive/smallcnn_no_min_epochs/` and were never
  evaluated on the test set.
- ResNet-18 was not affected.
- One run, `smallcnn_A_raw_s44`, is still under-fitted after the change (best validation
  0.669 at epoch 4, with no later epoch above it). It is reported as it is, not re-run.

### 1.5 Metrics and statistics
- **Metrics:** accuracy, balanced accuracy, **macro-F1** (main metric: every class counts
  equally), weighted-F1, and per-class precision and recall.
- **Seed mean ± sd:** variability caused by initialisation and data order.
- **Seed ensemble:** the average of the 3 seeds' probabilities. It is a more stable single
  model per variant and is used for the confusion matrices and paired tests.
- **McNemar exact test:** paired, on the same 94 test scans. It looks only at scans where
  one model is right and the other wrong.
- **Paired bootstrap:** 2,000 resamples of the test scans, giving a 95 % CI for
  Δ macro-F1 = B − A.
- **Within-source macro-F1:**
  - Kaggle: simple vs complex cyst.
  - Borna: Normal / PCOS / Dominant follicle.

  Each source holds only some of the classes, so the network could separate the two sources
  by their image format alone. Within-source scores remove that shortcut.

## 2. Results (test set, 94 scans)

### 2.1 Main comparison (`eval/summary.csv`, `eval/ensemble.csv`, `fig_main_results.png`)
| Network | Variant | Macro-F1, mean ± sd over seeds | Accuracy, mean | Ensemble macro-F1 | Ensemble weighted-F1 |
|---|---|---:|---:|---:|---:|
| ResNet-18 | **A_raw** | 0.776 ± 0.056 | 0.848 | **0.823** | 0.880 |
| ResNet-18 | **B_pre** | **0.797 ± 0.021** | 0.833 | 0.785 | 0.849 |
| ResNet-18 | **B_seg** | 0.776 ± 0.012 | 0.812 | 0.798 | 0.848 |
| ResNet-18 | B_crop | 0.774 ± 0.030 | 0.809 | 0.801 | 0.819 |
| ResNet-18 | B_he | 0.796 ± 0.056 | 0.819 | 0.820 | 0.841 |
| ResNet-18 | B_lee15 | 0.790 ± 0.062 | 0.840 | 0.787 | 0.836 |
| SmallCNN | **A_raw** | **0.681 ± 0.094** | 0.752 | **0.779** | 0.845 |
| SmallCNN | **B_pre** | 0.610 ± 0.108 | 0.681 | 0.696 | 0.759 |
| SmallCNN | **B_seg** | 0.586 ± 0.030 | 0.663 | 0.594 | 0.663 |
| Phase 4 RF | anatomical features | – | 0.532 | 0.493 | – |
| Phase 4 RF | acquisition-only (confound probe) | – | 0.489 | 0.481 | – |

### 2.2 Paired tests, B vs A_raw (`eval/comparisons.csv`)
| Network | Comparison | Δ seed mean | Seeds where B is better | Δ ensemble (95 % CI) | A✓B✗ / A✗B✓ | McNemar p |
|---|---|---:|---:|---|---:|---:|
| ResNet-18 | B_pre | +0.021 | 2/3 | −0.038 (−0.096, +0.010) | 5 / 2 | 0.45 |
| ResNet-18 | B_seg | −0.000 | 1/3 | −0.025 (−0.078, +0.026) | 6 / 3 | 0.51 |
| ResNet-18 | B_crop | −0.002 | 2/3 | −0.022 (−0.106, +0.101) | 9 / 3 | 0.15 |
| ResNet-18 | B_he | +0.020 | 1/3 | −0.003 (−0.081, +0.114) | 7 / 3 | 0.34 |
| ResNet-18 | B_lee15 | +0.014 | 3/3 | −0.036 (−0.199, +0.119) | 8 / 4 | 0.39 |
| SmallCNN | B_pre | −0.071 | 1/3 | **−0.083 (−0.158, −0.029)** | 8 / 0 | **0.008** |
| SmallCNN | B_seg | −0.095 | 0/3 | **−0.186 (−0.308, −0.082)** | 17 / 1 | **0.0001** |

### 2.3 Within-source (`fig_within_source.png`; macro-F1, mean over seeds)
| Network | Variant | Kaggle: simple vs complex | Borna: Normal / PCOS / DF |
|---|---|---:|---:|
| ResNet-18 | A_raw | **0.901** | 0.705 |
| ResNet-18 | B_pre | 0.854 | **0.780** |
| ResNet-18 | B_seg | 0.824 | 0.750 |
| ResNet-18 | B_crop | 0.829 | 0.747 |
| ResNet-18 | B_he | 0.850 | 0.775 |
| ResNet-18 | B_lee15 | 0.869 | 0.756 |
| SmallCNN | A_raw | 0.891 | 0.541 |
| SmallCNN | B_pre | 0.716 | 0.560 |
| SmallCNN | B_seg | 0.701 | 0.527 |
| Phase 4 RF | anatomical | 0.527 | 0.577 |
| Phase 4 RF | acquisition-only | 0.488 | 0.476 |

Cross-source errors are almost absent: at most 1 of 53 Kaggle scans and 1 of 41 Borna scans
is predicted as a class of the other source. So the networks always know the source, and
all the difficulty is within a source.

### 2.4 Per-class (seed ensemble, `eval/per_class_ensemble.csv`, `fig_confusion.png`)
ResNet-18 A_raw precision / recall:

| Class | Precision | Recall | Test scans |
|---|---:|---:|---:|
| Normal | 1.00 | 0.40 | 5 |
| PCOS | 0.70 | 0.88 | 16 |
| Simple cyst | 1.00 | 0.85 | 27 |
| Complex cyst | 0.90 | 1.00 | 26 |
| Dominant follicle | 0.90 | 0.90 | 20 |

B_pre is within ±1–2 scans of these numbers for every class. Errors that occur in every
model:
- **Normal → PCOS** (3 of 5 Normal scans).
- **PCOS ↔ Dominant follicle.**
- **Simple → Complex cyst** (3–4 scans).

### 2.5 Where do the networks look? (Grad-CAM, seed 42, `gradcam/`)
The share of the Grad-CAM map's mass that falls on each region, compared with that
region's share of the image area (mean over the 94 test scans):

| Network | Variant | Outside sector (area 0.46) | Padding (area 0.13) | Segmented structures (area 0.03) |
|---|---|---:|---:|---:|
| ResNet-18 | A_raw | 0.350 | 0.062 | 0.052 |
| ResNet-18 | B_pre | 0.321 | 0.055 | 0.057 |
| ResNet-18 | B_seg | 0.297 | 0.055 | 0.060 |
| SmallCNN | A_raw | 0.400 | **0.155** | 0.030 |
| SmallCNN | B_pre | 0.389 | 0.144 | 0.026 |
| SmallCNN | B_seg | 0.376 | 0.122 | 0.041 |

- **ResNet-18:**
  - It puts about twice as much attention on the segmented follicles and cysts as their
    area would suggest (0.05–0.06 of the mass on 0.03 of the area).
  - It looks at the padding and the background less than their size.
  - Preprocessing moves attention a little from the background to the anatomy. On Kaggle
    scans, the outside-sector mass is A_raw 0.383 → B_pre 0.336 → B_seg 0.319 (area 0.52).
- **SmallCNN:** attention is spread almost uniformly, with no enrichment of the structures.
  On Borna scans it puts 0.35 of its mass on the padding bars, more than their area.
- **Qualitative** (`fig_gradcam_examples.png`): on some Kaggle raw scans ResNet-18 A_raw
  focuses on the body-marker icon or measurement graphics in the corner. B_pre focuses on
  the cyst itself in the same scans.

The B_crop "structures" share is 0 because the mask was cached only for letterbox geometry.

## 3. Interpretation (for the Discussion section)
1. **The hypothesis is not supported on this data.**
   - ResNet-18: preprocessed and segmented inputs perform the same as raw images. Every
     ResNet Δ CI contains 0, McNemar p ≥ 0.15, and the seed-mean and ensemble differences
     have opposite signs.
   - SmallCNN: preprocessed inputs are **significantly worse** (B_pre −0.08, B_seg −0.19
     macro-F1).
   - Report this honestly. A negative result with a clean protocol is a valid finding.
2. **Why no gain for ResNet-18?** The first convolution layers of a pretrained CNN already
   learn local contrast normalisation and smoothing, so CLAHE + Lee duplicate something the
   network can do itself. Speckle also carries texture information (tissue echogenicity,
   internal echoes of complex cysts), and smoothing removes part of it. Kaggle simple vs
   complex is exactly the decision that depends on internal echoes, and it is where B is
   lowest (0.854 vs 0.901). Strong smoothing (Lee 15) did not hurt more than Lee 7, so the
   loss is small.
3. **Why does SmallCNN suffer more?** Trained from scratch on 853 images, it has no prior
   features, so the information that preprocessing removes (fine texture, grey-level
   distribution) is harder for it to rebuild. In B_seg one of the three input channels is
   a binary mask. The mask misses most large cysts (Phase 3: 22 simple and 16 complex
   images have no segmented object), which explains the B_seg drop on Kaggle cysts
   (complex-cyst recall 0.54).
4. **Where preprocessing does help: Borna (Normal / PCOS / Dominant follicle).** Here every
   ResNet B variant is above A_raw: 0.75–0.78 vs 0.705, with B_pre the best. Borna contains
   phone photos of the screen with uneven brightness, and CLAHE corrects exactly that.
   However, these are only 41 scans, the A_raw seed sd is 0.078, and this split was not a
   pre-planned test. Present it as an observation, not a proven effect.
5. **The A_raw advantage on Kaggle may partly come from annotations.** A_raw keeps the
   caliper marks and text, which B removes by inpainting, and Grad-CAM shows some raw
   predictions resting on corner graphics. The CNNs also never confuse the two sources. So
   part of the raw-image accuracy can come from acquisition shortcuts rather than anatomy,
   which supports the Phase 4 confound probe (acquisition features alone: macro-F1 0.48).
6. **Removing the padding bars (B_crop) changes little** (Δ −0.002 seed mean). The network
   does not depend on the letterbox bars, which matches the Grad-CAM padding share being
   below its area for ResNet-18.
7. **CNN ≫ handcrafted features:** 0.78–0.82 vs 0.49 macro-F1. The geometric features of
   Phase 4 could not separate simple from complex cysts (Phase 4 §5), but the CNN reaches
   0.90 within-source because it sees internal texture directly.
8. **Global HE ≈ CLAHE for the CNN** (0.796 vs 0.797). The local contrast limit of CLAHE
   matters for segmentation (Phase 2/3) but not for the classifier.

## 4. Limitations
- **Small test set:** only 94 test scans and **5 Normal scans**, so one Normal scan changes
  Normal recall by 0.20. The bootstrap CIs are about ±0.1 macro-F1; effects smaller than
  that cannot be detected.
- **Seeds:** 3 seeds per configuration, a CPU-only budget. The seed sd (up to 0.11 for
  SmallCNN) is about as large as the A–B differences.
- **Preprocessing goal:** the parameters were chosen in Phase 2/3 for image quality and
  segmentation, not tuned for classification. Tuning them on validation would be a
  separate experiment.
- **Under-fitted run:** `smallcnn_A_raw_s44` is under-fitted. This makes the SmallCNN
  A_raw mean *lower*, so the SmallCNN "A > B" conclusion is conservative.
- **Hybrid dataset:** the classes come from two sources, so source and class are partly
  aligned (see Phase 1/4). Within-source results are the fairest comparison.
- **Grad-CAM** is coarse (7×7 for ResNet-18) and shows where the evidence is, not why.

## 5. Likely defense questions
1. *Your hypothesis failed. Is the project a failure?* No. The aim was to test it with a
   leakage-free, paired and statistically checked design. A negative result tells
   practitioners not to expect gains from CLAHE + speckle filtering before a pretrained
   CNN. A positive result would have been just as easy to report.
2. *Why macro-F1 and not accuracy?* The classes are imbalanced (5 Normal vs 27 simple-cyst
   test scans). Accuracy is dominated by the large classes; macro-F1 weights every class
   equally.
3. *Why McNemar and not a t-test?* Both models are evaluated on the *same* scans, so the
   errors are paired. McNemar uses only the discordant scans (b, c) and tests b = c with an
   exact binomial test, so no normality is assumed.
4. *What does the bootstrap CI mean?* Resampling the test scans 2,000 times gives the
   distribution of the B − A difference that we would see on similar test sets. If 0 is
   inside the 95 % interval, there is no evidence of a difference.
5. *Why do the seed mean and ensemble give opposite signs for ResNet B_pre?* Because both
   are within noise. The mean of three single models and one averaged model are different
   estimators, and their ordering flips when the true difference is about 0.
6. *You changed the protocol after seeing results. Isn't that tuning?* The change
   (min_epochs) was decided from the *validation* curves only. It was applied to every
   SmallCNN run, A and B alike, and the test set was not used until all runs were done. The
   old runs are archived.
7. *Why weight the loss by class?* Without weights the optimiser can ignore Normal (27 of
   853 training images) at almost no cost. w_k = N/(K·n_k) makes every class contribute
   equally to the expected loss.
8. *Why ImageNet weights for ultrasound?* The early filters (edges, blobs, textures) are
   generic. With 478 independent training scans a from-scratch ResNet would overfit. The
   SmallCNN results (0.68 vs 0.78) show the benefit of the prior.
9. *How do you know the network isn't just reading the source?* It does know the source
   (no cross-source errors). That is why within-source metrics, B_crop and the Grad-CAM
   region shares are reported. Within Borna and within Kaggle the CNN still reaches
   0.70–0.90, well above the acquisition-only probe (0.48).
10. *What is Grad-CAM, in one line?* It weights the last convolutional feature maps by the
    average gradient of the class score with respect to each map, then sums and applies
    ReLU. The result is a heat map of the pixels that increased that class's score.
11. *Why is Normal recall so low?* There are only 27 Normal training scans. They are phone
    photos with a different look, and with few small follicles they resemble PCOS scans
    with few visible follicles. In the test set, 2 of 5 is correct.

## 6. External code and models (to disclose)
- PyTorch / torchvision, including the ResNet-18 architecture and ImageNet weights.
- scikit-learn (metrics), SciPy (binomial test) and OpenCV.
- Grad-CAM, the SmallCNN, the training loop, the paired bootstrap and all preprocessing
  and segmentation are my own implementations.
