"""Edge detection.

  sobel_magnitude  |grad f| = sqrt(Gx^2 + Gy^2), Gx/Gy = 3x3 Sobel kernels
                   (a derivative in one direction combined with smoothing [1 2 1] in the other)
  canny_auto       Canny (1986): Gaussian smoothing -> Sobel gradient -> non-maximum
                   suppression (thin edges to 1 px along the gradient direction) -> hysteresis
                   with two thresholds (strong edges seed, weak edges kept only if connected).
                   Thresholds set automatically from the median grey level of the ROI
                   ("sigma rule": low = (1-s) * median, high = (1+s) * median), so the same
                   code adapts to dark and bright images.

Edges serve two purposes in the pipeline: (1) a qualitative/quantitative check that
preprocessing turns speckle "edges" into real structural edges, and (2) the gradient
magnitude is the relief ("topographic surface") for the gradient-based watershed.
"""
from __future__ import annotations

import cv2
import numpy as np


def sobel_magnitude(img: np.ndarray, blur_sigma: float = 1.0) -> np.ndarray:
    g = img.astype(np.float32)
    if blur_sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), blur_sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def canny_auto(img: np.ndarray, mask: np.ndarray | None = None, s: float = 0.33,
               blur_sigma: float = 1.4) -> np.ndarray:
    g = cv2.GaussianBlur(img, (0, 0), blur_sigma) if blur_sigma > 0 else img
    vals = g[mask > 0] if mask is not None and mask.any() else g.ravel()
    med = float(np.median(vals))
    lo, hi = max(0, (1 - s) * med), min(255, (1 + s) * med)
    hi = max(hi, lo + 10)                       # dark images: keep a usable gap
    e = cv2.Canny(g, lo, hi, L2gradient=True)
    if mask is not None:
        e[cv2.erode(mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0] = 0
    return e
