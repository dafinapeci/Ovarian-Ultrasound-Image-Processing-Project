"""Point operations: the output grey level depends only on the input grey level at the same
pixel, s = T(r), possibly with T chosen per region (CLAHE).

Implemented
  contrast_stretch   linear mapping of the [p_lo, p_hi] percentiles onto [0, 255]
  gamma              s = 255 (r/255)^gamma
  global_he          histogram equalisation, T(r) = 255 * CDF(r)
  clahe_cv           OpenCV CLAHE (used in the pipeline, fast)
  clahe_numpy        own step-by-step CLAHE, written to understand / defend the algorithm;
                     verified against OpenCV in scripts/phase2_real_study.py
"""
from __future__ import annotations

import cv2
import numpy as np


def contrast_stretch(img: np.ndarray, mask: np.ndarray | None = None,
                     p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    """s = 255 * (r - a) / (b - a), clipped; a, b = percentiles computed inside ``mask``.

    Percentiles instead of min/max make the mapping robust to a few saturated pixels
    (text, calipers) that would otherwise dictate the stretch.
    """
    vals = img[mask > 0] if mask is not None and mask.any() else img.ravel()
    a, b = np.percentile(vals, [p_lo, p_hi])
    if b <= a:
        return img.copy()
    out = (img.astype(np.float32) - a) * (255.0 / (b - a))
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma(img: np.ndarray, g: float) -> np.ndarray:
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def global_he(img: np.ndarray) -> np.ndarray:
    """Histogram equalisation: maps grey levels through the cumulative histogram so the output
    histogram is (approximately) flat. Uses ONE mapping for the whole image."""
    return cv2.equalizeHist(img)


def clahe_cv(img: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(img)


def clahe_numpy(img: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation, written out step by step.

    1. Split the image into tiles x tiles regions.
    2. For each region compute the 256-bin histogram h(r).
    3. CLIP: limit = max(1, clip_limit * region_area / 256). Counts above the limit are cut
       and the excess is redistributed uniformly over all bins. Clipping bounds the slope of
       the mapping (slope of the CDF = h(r)), which bounds how much noise in nearly uniform
       regions (e.g. speckle in homogeneous tissue) can be amplified.
    4. Mapping per region: T_k(r) = round(255 * CDF_k(r) / region_area).
    5. Each pixel is mapped with a BILINEAR interpolation of the mappings of the 4 nearest
       region centres; this removes the block artefacts that a per-tile mapping would cause.
    Matches OpenCV's implementation (integer redistribution, interpolation grid) so the two
    can be compared pixel by pixel. Assumes image size divisible by ``tiles`` (true for 256).
    """
    H, W = img.shape
    th, tw = H // tiles, W // tiles
    area = th * tw
    limit = max(int(clip_limit * area / 256), 1)
    luts = np.empty((tiles, tiles, 256), np.float32)
    for ty in range(tiles):
        for tx in range(tiles):
            hist = np.bincount(img[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw].ravel(),
                               minlength=256).astype(np.int64)
            if clip_limit > 0:
                excess = int(np.maximum(hist - limit, 0).sum())
                hist = np.minimum(hist, limit)
                batch, residual = divmod(excess, 256)
                hist += batch
                if residual:                              # spread the remainder evenly
                    step = max(256 // residual, 1)
                    idx = np.arange(0, 256, step)[:residual]
                    hist[idx] += 1
            luts[ty, tx] = np.clip(np.round(np.cumsum(hist) * (255.0 / area)), 0, 255)

    # bilinear interpolation between region mappings (OpenCV grid: centres at (k + 0.5) * size)
    yf = np.arange(H) / th - 0.5
    xf = np.arange(W) / tw - 0.5
    y1 = np.floor(yf).astype(int); x1 = np.floor(xf).astype(int)
    ya = (yf - y1)[:, None]; xa = (xf - x1)[None, :]
    y2 = np.clip(y1 + 1, 0, tiles - 1); x2 = np.clip(x1 + 1, 0, tiles - 1)
    y1 = np.clip(y1, 0, tiles - 1); x1 = np.clip(x1, 0, tiles - 1)
    Y1, X1 = np.meshgrid(y1, x1, indexing="ij")
    Y2, X2 = np.meshgrid(y2, x2, indexing="ij")
    v = img
    out = ((1 - ya) * ((1 - xa) * luts[Y1, X1, v] + xa * luts[Y1, X2, v]) +
           ya * ((1 - xa) * luts[Y2, X1, v] + xa * luts[Y2, X2, v]))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
