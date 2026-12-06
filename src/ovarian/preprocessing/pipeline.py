"""The frozen Phase 2 preprocessing pipeline, used unchanged by Phase 3 (segmentation) and
Phase 5 (Experiment B). All parameters come from configs/config.yaml -> ``preprocess``.

    raw (any size, colour or grey)
      -> standardize: grey, inpaint coloured overlays, letterbox to SIZE x SIZE, sector mask
      -> CLAHE (point operation, local histogram equalisation)
      -> speckle filter (adaptive Lee by default)
      -> background outside the scan sector set to 0

Order CLAHE -> filter was chosen experimentally (phantom experiment E2, docs/phase2_*.md).
"""
from __future__ import annotations

import numpy as np

from . import point_ops, speckle_filters
from .standardize import standardize

DEFAULTS = {"size": 256, "inpaint_overlays": True, "order": "clahe_first", "geometry": "letterbox",
            "point_op": "clahe",          # 'clahe' | 'he' (global histogram equalisation, ablation)
            "clahe": {"clip_limit": 2.0, "tiles": 8},
            "filter": {"name": "lee", "params": {"win": 7}}}


def params_from_config(cfg: dict, for_segmentation: bool = False) -> dict:
    """Pipeline parameters from config.yaml. ``for_segmentation`` swaps in the stronger
    filter used to compute masks in Phase 3 (shape matters there, texture does not)."""
    p = {k: v for k, v in cfg["preprocess"].items() if k != "segmentation_filter"}
    if for_segmentation:
        p["filter"] = cfg["preprocess"]["segmentation_filter"]
    return p


def preprocess(img: np.ndarray, p: dict | None = None) -> dict[str, np.ndarray]:
    """Return every intermediate stage (handy for figures and the live demo)."""
    p = {**DEFAULTS, **(p or {})}
    st = standardize(img, p["size"], p["inpaint_overlays"], p["geometry"])
    g = st["gray"]
    fn = getattr(speckle_filters, p["filter"]["name"])

    def enh(x):
        if p["point_op"] == "he":
            return point_ops.global_he(x)
        c = p["clahe"]
        return point_ops.clahe_cv(x, c["clip_limit"], c["tiles"]) if c["clip_limit"] > 0 else x

    if p["order"] == "clahe_first":
        intermediate = enh(g)                                   # after CLAHE
        final = fn(intermediate, **p["filter"]["params"])       # after CLAHE + filter
    else:
        intermediate = fn(g, **p["filter"]["params"])           # after filter
        final = enh(intermediate)                               # after filter + CLAHE
    final = final.copy()
    final[st["sector"] == 0] = 0
    return {"standardized": g, "intermediate": intermediate, "final": final,
            "sector": st["sector"], "valid": st["valid"], "overlay": st["overlay"]}
