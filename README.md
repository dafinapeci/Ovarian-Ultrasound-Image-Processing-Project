# CENG471 Term Project: Ovarian Ultrasound Segmentation & Classification

Gazi University, CENG471 Introduction to Image Processing, 2026–2027 Fall (solo project).

An image-processing pipeline (CLAHE → speckle filtering → Otsu / Watershed / morphology →
geometric features) feeding a multi-class CNN. Experiment A trains the CNN on raw images and
Experiment B on preprocessed/segmented images.

## Directory structure

```
CENG471_Ovarian_Project/
├── configs/config.yaml          # ALL parameters (paths, classes, seed, thresholds)
├── src/ovarian/                 # importable library code (one module per stage)
│   ├── config.py                #   loads config, resolves paths
│   ├── utils.py                 #   seeding, Unicode-safe image I/O, environment report
│   ├── viz.py                   #   shared figure style (fixed colour per class)
│   ├── data/                    #   Phase 1: inventory, de-duplication, splitting
│   ├── preprocessing/           #   Phase 2: CLAHE, speckle filters, quality metrics, phantoms
│   ├── segmentation/            #   Phase 3: edges, Otsu, watershed, morphology
│   ├── features/                #   Phase 4: geometric descriptors
│   └── models/                  #   Phase 5: CNN, training loop, evaluation (+ tv_compat fallback)
├── scripts/                     # runnable entry points, one per experiment step + demo.py, demo_gui.py
├── simple_version/              # the same methods in 3 plain files (for reading and the presentation)
├── data/
│   ├── raw/borna/               # Borna et al. images (Normal / PCO / Dominant_Follicle)
│   └── splits/                  # train.csv / val.csv / test.csv (paths, labels, groups)
├── outputs/
│   ├── phase<N>/...             # report-ready figures (300 dpi) + CSV/JSON tables per phase
│   └── cache/                   # recomputable intermediates (git-ignored)
├── docs/                        # phase notes: theory, parameter justification, defense Q&A
└── report/                      # report draft + slides
```

## Data (two sources, read in place; paths in `configs/config.yaml` → `sources`)

| Classes | Source | Location |
|---|---|---|
| Normal, PCOS, Dominant Follicle | Borna et al. (2025), CC BY 4.0, [GitHub](https://github.com/HananSaadat/ovarian_ultrasound_dataset) | `data/raw/borna/` (extract the `.rar` there) |
| Simple Cyst, Complex Cyst | Kaggle Ovarian Ultrasound Image Dataset, [link](https://www.kaggle.com/datasets/ucimachinelearning/ovarian-ultrasound-image-dataset) | `~/Desktop/Ovarian-Ultrasound-Image-Dataset/Ovarian_US` |

`docs/phase1_dataset.md` explains why: Kaggle "Normal" is one scan and "PCOS" is three,
multiplied by augmentation.

## Setup (Windows, PowerShell)

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`requirements-lock.txt` pins the exact versions used for the reported results (Python
3.14.7, Windows 11). GPU training needs an NVIDIA driver ≥ 570 for the CUDA 12.8 build;
otherwise PyTorch runs on the CPU.

## Phase 1: dataset audit and leakage-safe split

```powershell
.venv\Scripts\python scripts\phase1_explore.py --set kaggle_audit   # Kaggle inventory + figures
.venv\Scripts\python scripts\phase1_audit_kaggle.py                 # MD5 / pHash / ORB duplication audit
.venv\Scripts\python scripts\phase1_explore.py --set project        # project-data inventory + figures
.venv\Scripts\python scripts\phase1_split.py                        # grouping + split -> data/splits/*.csv
```

The ORB matching takes about 3 minutes per class on first run; results are cached in
`outputs/cache/`. All randomness is seeded from `seed: 42`.

## Phase 2: preprocessing (CLAHE + speckle filtering)

```powershell
.venv\Scripts\python scripts\phase2_phantom_study.py   # synthetic phantoms: PSNR/SSIM/EPI, order, CLAHE sweep (~5 min)
.venv\Scripts\python scripts\phase2_real_study.py      # 100 training images: SSI, CNR, HE vs CLAHE, figures
```

Frozen pipeline: `src/ovarian/preprocessing/pipeline.py` with parameters from
`configs/config.yaml → preprocess` (grey → overlay inpainting → letterbox 256 → CLAHE 2.0/8×8
→ Lee 7×7). See `docs/phase2_preprocessing.md`.

## Phase 3: segmentation (Otsu, morphology, watershed)

```powershell
.venv\Scripts\python scripts\phase3_phantom_study.py   # tune/test phantoms: threshold, morphology, watershed, edges (~6 min)
.venv\Scripts\python scripts\phase3_real_study.py      # 100 training images: overlays + per-class statistics
```

Pipeline: `src/ovarian/segmentation/pipeline.py`, parameters in `configs/config.yaml →
segmentation` (3-class Otsu → opening r=3 → hole filling → log-distance watershed α=0.1 →
border/area object filters). See `docs/phase3_segmentation.md`.

## Phase 4: geometric features

```powershell
.venv\Scripts\python scripts\phase4_phantom_validation.py   # feature accuracy: ideal disks + test phantoms
.venv\Scripts\python scripts\phase4_extract.py              # features for all images -> outputs/phase4/*.csv (~1 min)
.venv\Scripts\python scripts\phase4_analysis.py             # train-only statistics, classifiers, confound probe
```

Features: `src/ovarian/features/geometry.py` (Crofton perimeter, circularity, solidity,
aspect, echo ratio, counts). See `docs/phase4_features.md`.

## Phase 5: CNN classification, Experiment A (raw) vs B (preprocessed)

```powershell
.venv\Scripts\python scripts\phase5_cache.py       # build the 256x256 input images of every variant (~10 min)
.venv\Scripts\python scripts\phase5_train.py       # all 27 runs on CPU (~7 h); restart to resume
.venv\Scripts\python scripts\phase5_evaluate.py    # test metrics, paired tests, figures -> outputs/phase5/eval/
.venv\Scripts\python scripts\phase5_gradcam.py     # where the networks look -> outputs/phase5/gradcam/
```

Models: ImageNet-pretrained ResNet-18 (torchvision, fine-tuned) and an own 4-block SmallCNN
trained from scratch (`src/ovarian/models/`). Input variants and hyper-parameters:
`configs/config.yaml` → `phase5`. Seeds 42, 43, 44. Checkpoints are written to
`outputs/checkpoints/` (git-ignored). See `docs/phase5_cnn.md`.

## Phase 6: robustness test, live demo, report and slides

```powershell
.venv\Scripts\python scripts\phase6_robustness.py   # degraded test scans, A vs B (~8 min) -> outputs/phase6/robustness/
.venv\Scripts\python scripts\phase6_diagram.py      # pipeline block diagram + Grad-CAM crop -> outputs/phase6/
.venv\Scripts\python scripts\demo.py --random       # LIVE DEMO: one test scan through the whole pipeline
.venv\Scripts\python scripts\demo.py --test 30 --perturb low_contrast --level severe
.venv\Scripts\python scripts\demo_gui.py           # LIVE DEMO, window version (same pipeline, same numbers)
.venv\Scripts\python report\build_report.py         # report/report.md -> report/report.docx
powershell -ExecutionPolicy Bypass -File report\export_pdf.ps1   # Word: update TOC, export report.pdf
.venv\Scripts\python report\build_slides.py         # report/slides.pptx (speaker notes included)
```

The demo opens a figure window. Add `--no-show` to only save it to `outputs/demo/`. See
`docs/phase6_demo_and_defense.md` for the demo run-sheet, talk timing and question bank.

### Demo with a graphical interface (`scripts/demo_gui.py`)

A Tkinter + Matplotlib window around the same project code (`src/ovarian`):
- **left panel:** pick a test scan (0–93), a random one or any image file; optionally degrade it
  (speckle, blur, low contrast, illumination, low resolution); choose ResNet-18 or SmallCNN;
- **Step by step:** the 10 stages one at a time with a short explanation (keys Left / Right):
  input, standardisation, CLAHE with histograms, Lee with its weight map W, 3-class Otsu with
  its thresholds, opening and hole filling, watershed with distance map and markers, Canny
  edges, features, CNN A vs B with Grad-CAM;
- **sliders:** CLAHE clip, Lee windows, opening radius and watershed α; every stage updates live.
  The CNN always uses the frozen settings it was trained with;
- **other tabs:** all stages on one page, CNN A vs B, a features table, and the saved test-set figures.

It reproduces the terminal demo exactly (test scan 30, severe low contrast: A_raw Normal 0.37,
B_pre PCOS 0.58).

## Simple version of the code (`simple_version/`)

The same methods written as plainly as possible in three files, for reading and for the class
presentation: `ovarian_project.py` (every method, PART 0–6), `experiments.py` (one function per
experiment) and `demo.py` (the demo step by step). It reads the same data, split and trained
checkpoints and gives identical results (checked: split, preprocessing, segmentation, features,
CLAHE vs OpenCV, phantoms and CNN probabilities). Its outputs go to `outputs/simple_version/`
(git-ignored).

```powershell
.venv\Scripts\python simple_version\demo.py list
.venv\Scripts\python simple_version\demo.py segment --test 32
.venv\Scripts\python simple_version\demo.py robust --test 30 --damage low_contrast --level severe
.venv\Scripts\python simple_version\experiments.py phase2_phantom
```

## Windows Smart App Control and PyTorch

With Smart App Control switched on, Windows 11 may block PyTorch's CUDA library
(`c10_cuda.dll`) and torchvision's compiled extension (`torchvision/_C.pyd`) with
`[WinError 4551] An Application Control policy has blocked this file`.
- Install the CPU build, which has no CUDA files (the GPU is not used for prediction anyway):
  `pip install --force-reinstall --no-deps torch==2.11.0+cpu torchvision==0.26.0+cpu --index-url https://download.pytorch.org/whl/cpu`
- If torchvision still cannot be loaded, `src/ovarian/models/tv_compat.py` takes over: it
  re-creates the ResNet-18 layout, Resize and Normalize in plain PyTorch with the same layer
  names, so the trained checkpoints load unchanged. All 27 trained networks give the same
  predictions on all 170 test images as the stored results (largest probability difference
  3e-7). Training with ImageNet weights and augmentation still needs real torchvision.

## Version control: what is and is not in the repository
- **Tracked:** all code (`src/`, `scripts/`, `simple_version/`, `report/*.py`), the config, the split files (`data/splits/`),
  the phase write-ups (`docs/`), the result figures and CSVs (`outputs/phase*/`), and the built report and slides.
- **Not tracked** (see `.gitignore`):
  - the dataset images (`data/raw/`, the Kaggle folder), because they are third-party; download them from the links above;
  - the trained weights (`outputs/checkpoints/`, `*.pt`, about 0.8 GB), which `scripts/phase5_train.py` regenerates;
  - the preprocessing cache (`outputs/cache/`), which `scripts/phase5_cache.py` regenerates.
  - the outputs of the simple version (`outputs/simple_version/`), which its scripts regenerate.
- The submitted version is identified by its git tag (for example `v1.0-submission`) and commit hash.

## License

Copyright (c) 2026 Dafina Peci. The code, documentation, report and figures of this project are
released under the [MIT License](LICENSE).

Third-party material keeps its own terms and is **not** covered by this licence:
- **Borna et al. (2025) ultrasound images:** CC BY 4.0, [GitHub](https://github.com/HananSaadat/ovarian_ultrasound_dataset). Not redistributed here.
- **Kaggle Ovarian Ultrasound Image Dataset:** the terms on its [Kaggle page](https://www.kaggle.com/datasets/ucimachinelearning/ovarian-ultrasound-image-dataset). Not redistributed here.
- **ResNet-18 architecture and ImageNet weights:** torchvision, BSD-3-Clause. The weights are downloaded by torchvision and not stored here.
- **Libraries:** the libraries in `requirements.txt` keep their own licences.
