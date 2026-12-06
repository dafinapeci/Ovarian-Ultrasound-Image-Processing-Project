"""Per-object and per-image features computed from the Phase 3 segmentation.

OBJECT FEATURES (one row per segmented dark structure; skimage.measure.regionprops)
  area             number of pixels A
  perimeter        boundary length P. On a pixel grid the true length must be ESTIMATED:
                     'perimeter'         chain code along the 4-connected border with
                                         corner weights (skimage default)
                     'perimeter_crofton' Crofton formula: count how many times lines in
                                         4 directions cross the object and integrate
                                         (Cauchy-Crofton: length = pi/2 * mean projection)
                   Which estimator is less biased is measured on ideal disks in
                   scripts/phase4_phantom_validation.py.
  circularity      4 pi A / P^2     = 1 for a perfect disk, < 1 for elongated or ragged
                   outlines. Simple cysts and follicles are round; complex cysts and merged
                   regions are irregular.
  eccentricity     of the ellipse with the same second moments: 0 = circle, -> 1 = line
  solidity         A / area(convex hull): 1 for convex shapes, lower for lobulated outlines
  extent           A / area(bounding box)
  eq_diameter      diameter of the disk with the same area, sqrt(4A/pi)
  rel_diameter     eq_diameter / eq_diameter(scan sector): a size measure that does not
                   depend on the image zoom, which differs between scanners (no mm scale)
ECHO FEATURES (measured on the STANDARDISED grey image, i.e. before CLAHE and filtering, so
the grey levels are the scanner's own)
  mean_in          mean grey level inside the object
  echo_ratio       mean_in / mean of a tissue ring 3-9 px outside the object. A truly
                   anechoic structure (simple cyst, follicle) has a ratio near 0; internal
                   echoes (debris, septa, solid parts = complex cyst) raise it.
  internal_cv      std_in / mean_in: internal heterogeneity

IMAGE FEATURES (aggregates per image) - see image_features(). Two families:
  ANATOMICAL  derived from the objects (count, sizes, shapes, echo of the largest object)
  NUISANCE    describe the acquisition, not the anatomy (padding, sector size, brightness).
              They are kept SEPARATE and used only to probe how much the source/scanner
              reveals the class (shortcut risk), never as diagnostic features.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import regionprops

from ..segmentation.morphology import disk

OBJECT_COLUMNS = ["area", "perimeter", "perimeter_crofton", "circularity", "eccentricity",
                  "solidity", "extent", "eq_diameter", "rel_diameter", "major_axis", "minor_axis",
                  "aspect", "mean_in", "echo_ratio", "internal_cv", "cy", "cx"]

ANATOMICAL = ["n_objects", "n_small", "dark_area_frac", "largest_area_frac", "largest_rel_diameter",
              "largest_circularity", "largest_solidity", "largest_eccentricity", "largest_echo_ratio",
              "largest_internal_cv", "median_rel_diameter", "cv_rel_diameter", "mean_circularity",
              "mean_echo_ratio"]
NUISANCE = ["pad_frac", "sector_frac", "sector_mean", "sector_std", "aspect_hw"]

SMALL_REL_DIAMETER = 0.10      # "follicle-sized": < 10 % of the sector's equivalent diameter


def circularity(area: float, perimeter: float) -> float:
    return float(4 * np.pi * area / perimeter ** 2) if perimeter > 0 else np.nan


def object_features(labels: np.ndarray, gray: np.ndarray, sector: np.ndarray) -> list[dict]:
    """One dict per labelled object (labels > 0)."""
    sector_eqd = np.sqrt(4 * (sector > 0).sum() / np.pi) or 1.0
    any_obj = (labels > 0).astype(np.uint8)
    near = cv2.dilate(any_obj, disk(3))
    rows = []
    for rp in regionprops(labels, intensity_image=gray):
        m = (labels == rp.label).astype(np.uint8)
        ring = (cv2.dilate(m, disk(9)) > 0) & (cv2.dilate(m, disk(3)) == 0) & (sector > 0) & (near == 0)
        inside = gray[m > 0].astype(np.float64)
        mean_ring = float(gray[ring].mean()) if ring.any() else np.nan
        mean_in = float(inside.mean())
        p = float(rp.perimeter)
        rows.append({
            "label": rp.label, "area": float(rp.area), "perimeter": p,
            "perimeter_crofton": float(rp.perimeter_crofton),
            "circularity": circularity(rp.area, rp.perimeter_crofton),
            "eccentricity": float(rp.eccentricity), "solidity": float(rp.solidity),
            "extent": float(rp.extent), "eq_diameter": float(rp.equivalent_diameter_area),
            "rel_diameter": float(rp.equivalent_diameter_area / sector_eqd),
            "major_axis": float(rp.axis_major_length), "minor_axis": float(rp.axis_minor_length),
            "aspect": float(rp.axis_minor_length / rp.axis_major_length) if rp.axis_major_length else np.nan,
            "mean_in": mean_in,
            "echo_ratio": mean_in / mean_ring if mean_ring and mean_ring > 0 else np.nan,
            "internal_cv": float(inside.std() / mean_in) if mean_in > 0 else np.nan,
            "cy": float(rp.centroid[0]), "cx": float(rp.centroid[1]),
        })
    return rows


def image_features(objs: list[dict], sector: np.ndarray, valid: np.ndarray, gray: np.ndarray,
                   raw_shape: tuple[int, int]) -> dict:
    sec_area = max(int((sector > 0).sum()), 1)
    f = {
        # nuisance / acquisition descriptors
        "pad_frac": float(1 - (valid > 0).mean()),
        "sector_frac": float(sec_area / sector.size),
        "sector_mean": float(gray[sector > 0].mean()) if sec_area > 1 else np.nan,
        "sector_std": float(gray[sector > 0].std()) if sec_area > 1 else np.nan,
        "aspect_hw": float(raw_shape[0] / raw_shape[1]),
        # anatomical descriptors
        "n_objects": len(objs),
        "n_small": sum(o["rel_diameter"] < SMALL_REL_DIAMETER for o in objs),
        "dark_area_frac": float(sum(o["area"] for o in objs) / sec_area),
    }
    if objs:
        big = max(objs, key=lambda o: o["area"])
        rel = np.array([o["rel_diameter"] for o in objs])
        areas = np.array([o["area"] for o in objs])
        f.update({
            "largest_area_frac": big["area"] / sec_area, "largest_rel_diameter": big["rel_diameter"],
            "largest_circularity": big["circularity"], "largest_solidity": big["solidity"],
            "largest_eccentricity": big["eccentricity"], "largest_echo_ratio": big["echo_ratio"],
            "largest_internal_cv": big["internal_cv"],
            "median_rel_diameter": float(np.median(rel)),
            "cv_rel_diameter": float(rel.std() / rel.mean()) if len(rel) > 1 else 0.0,
            "mean_circularity": float(np.average([o["circularity"] for o in objs], weights=areas)),
            "mean_echo_ratio": float(np.nanmean([o["echo_ratio"] for o in objs])),
        })
    else:
        # no dark structure found: size/count features are 0, shape/echo features undefined
        f.update({k: 0.0 for k in ["largest_area_frac", "largest_rel_diameter", "median_rel_diameter",
                                   "cv_rel_diameter"]})
        f.update({k: np.nan for k in ["largest_circularity", "largest_solidity", "largest_eccentricity",
                                      "largest_echo_ratio", "largest_internal_cv", "mean_circularity",
                                      "mean_echo_ratio"]})
    return f
