"""PHASE 3b - Segmentation of REAL training images (no ground truth -> visual + statistics).

Uses the same 100 training images as Phase 2 (outputs/phase2/real/sample.csv) and the frozen
parameters in configs/config.yaml -> segmentation. Two inputs are compared:
  raw         standardised grey image (no CLAHE, no speckle filter)
  processed   Phase 2 segmentation variant (CLAHE 2/8x8 -> Lee 15x15)
Statistics per class: number of objects, area fraction of the sector, largest object.
These are sanity checks (e.g. PCOS should show several small follicles, a simple cyst one
large region), not accuracy measurements.
Outputs: outputs/phase3/real/
    .venv\\Scripts\\python scripts\\phase3_real_study.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.preprocessing.pipeline import params_from_config, preprocess  # noqa: E402
from ovarian.segmentation.pipeline import segment  # noqa: E402
from ovarian.utils import imread_any, set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

PER_CLASS_FIG = 4


def overlay(gray: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Grey image with each object's outline drawn in a distinct colour (RGB)."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    rng = np.random.default_rng(7)
    for k in range(1, int(labels.max()) + 1):
        m = (labels == k).astype(np.uint8)
        if not m.any():
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        col = tuple(int(v) for v in rng.integers(80, 256, 3))
        cv2.drawContours(rgb, cnts, -1, col, 1)
    return rgb


def stats(labels: np.ndarray, sector: np.ndarray) -> dict:
    areas = np.bincount(labels.ravel())[1:]
    areas = areas[areas > 0]
    return {"n_objects": len(areas), "area_frac": float(areas.sum() / max((sector > 0).sum(), 1)),
            "largest_area": int(areas.max()) if len(areas) else 0,
            "median_area": float(np.median(areas)) if len(areas) else 0.0}


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase3" / "real"
    out.mkdir(parents=True, exist_ok=True)
    seg_p = cfg["segmentation"]
    pre_seg = params_from_config(cfg, for_segmentation=True)
    pre_cnn = params_from_config(cfg)
    sample = pd.read_csv(cfg["paths"]["outputs"] / "phase2" / "real" / "sample.csv")
    names = cfg["class_names"]

    rows, keep = [], {}
    for _, r in sample.iterrows():
        raw = imread_any(image_path(cfg, r["rel_path"]))
        pp = preprocess(raw, pre_seg)
        cnn = preprocess(raw, pre_cnn)["final"]
        sec = pp["sector"]
        o_proc = segment(pp["final"], sec, seg_p)
        o_raw = segment(pp["standardized"], sec, seg_p)
        rows.append({"rel_path": r["rel_path"], "class": r["class_name"], "input": "processed",
                     **stats(o_proc["labels"], sec)})
        rows.append({"rel_path": r["rel_path"], "class": r["class_name"], "input": "raw",
                     **stats(o_raw["labels"], sec)})
        keep.setdefault(r["class_name"], []).append((r, pp, cnn, o_proc, o_raw))
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image_stats.csv", index=False)
    summ = (df.groupby(["class", "input"])[["n_objects", "area_frac", "largest_area", "median_area"]]
            .median().unstack("input").reindex(names).round(3))
    summ.to_csv(out / "class_stats.csv")
    print("Median per image, by class (processed vs raw input):\n", summ.to_string())
    none_found = df[(df["input"] == "processed") & (df["n_objects"] == 0)].groupby("class").size()
    print("\nImages with NO object found (processed):\n", none_found.reindex(names).fillna(0).astype(int).to_string())

    # ---- figure: per class, the first PER_CLASS_FIG images: CNN input with object outlines
    fig, axes = plt.subplots(len(names), PER_CLASS_FIG, figsize=(2.3 * PER_CLASS_FIG, 2.35 * len(names)))
    for i, name in enumerate(names):
        for k in range(PER_CLASS_FIG):
            ax = axes[i, k]
            ax.axis("off")
            if k >= len(keep[name]):
                continue
            r, pp, cnn, o_proc, _ = keep[name][k]
            ax.imshow(overlay(cnn, o_proc["labels"]))
            ax.set_title(f"{Path(r['rel_path']).name}  n={int(len(np.unique(o_proc['labels'])) - 1)}", fontsize=7)
            if k == 0:
                ax.text(-0.06, 0.5, name, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=9)
    fig.suptitle("Segmented dark structures (outlines) on real training images", fontweight="bold")
    fig.tight_layout()
    viz.save(fig, out / "fig_real_segmentation.png")

    # ---- figure: raw vs processed input, one image per class
    fig, axes = plt.subplots(2, len(names), figsize=(2.4 * len(names), 6.0))
    for i, name in enumerate(names):
        r, pp, cnn, o_proc, o_raw = keep[name][0]
        for row, (lab, img, t) in enumerate([(o_raw["labels"], pp["standardized"], "raw"),
                                             (o_proc["labels"], pp["final"], "CLAHE -> Lee 15")]):
            axes[row, i].imshow(overlay(img, lab))
            axes[row, i].axis("off")
            axes[row, i].set_title(f"{name}\n{t}: n={int(len(np.unique(lab)) - 1)}" if row == 0
                                   else f"{t}: n={int(len(np.unique(lab)) - 1)}", fontsize=8)
    fig.suptitle("Same segmentation parameters on raw vs. preprocessed input", fontweight="bold")
    fig.tight_layout(h_pad=2.0)
    viz.save(fig, out / "fig_real_raw_vs_processed.png")


if __name__ == "__main__":
    main()
