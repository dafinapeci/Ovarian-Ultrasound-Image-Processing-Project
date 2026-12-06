"""Phase 3 segmentation pipeline: preprocessed image -> labelled follicles / cysts.

    preprocessed image (Phase 2, segmentation variant: CLAHE -> Lee 15x15)
      -> threshold inside the scan sector (3-class Otsu: darkest class = anechoic candidates)
      -> opening (remove speckle specks) -> [closing] -> hole filling        (mask level)
      -> marker-controlled distance watershed (split touching follicles and
         separate cysts from attached dark tissue strands)
      -> per-object filters: drop objects touching the sector border, drop tiny objects
      -> labels (one integer id per follicle / cyst)  + Canny edge map for display
The object filters come AFTER the watershed: on real images a cyst is often connected to
dark tissue that reaches the sector border; filtering whole blobs threw the cyst away too
(found on training images, docs/phase3_segmentation.md).
Parameters: configs/config.yaml -> segmentation (chosen in scripts/phase3_phantom_study.py).
"""
from __future__ import annotations

import numpy as np

from . import morphology, threshold
from .edges import canny_auto
from .watershed import split

DEFAULTS = {"threshold": "otsu", "block": 51, "c": 10.0, "open_r": 2, "close_r": 1, "fill": True,
            "watershed": "distance", "h": 1.5, "alpha": None, "smooth": 1.0, "remove_border": True,
            "max_border_frac": 0.0, "min_area": 30}


def segment(img: np.ndarray, roi: np.ndarray, p: dict | None = None) -> dict:
    p = {**DEFAULTS, **(p or {})}
    if p["threshold"] == "adaptive":
        binary = threshold.adaptive(img, roi, p["block"], p["c"])
    else:
        binary = threshold.METHODS[p["threshold"]](img, roi)
    st = morphology.clean_mask(binary, p["open_r"], p["close_r"], p["fill"])
    ws = split(st["filled"], img, p["watershed"], p["h"], p["smooth"], p["alpha"])
    labels = morphology.filter_objects(ws["labels"], roi, p["min_area"], p["remove_border"],
                                       max_border_frac=p["max_border_frac"])
    st["final"] = ((labels > 0) * 255).astype(np.uint8)
    return {"mask_stages": st, "labels_before_filter": ws["labels"], "labels": labels,
            "dist": ws["dist"], "markers": ws["markers"], "edges": canny_auto(img, roi)}


def phantom_roi(ovary: np.ndarray) -> np.ndarray:
    """On phantoms the 'scan sector' is the whole image; segmentation is evaluated inside the
    ovary, the anatomical ROI (cf. the sector mask on real images)."""
    return (ovary > 0).astype(np.uint8) * 255
