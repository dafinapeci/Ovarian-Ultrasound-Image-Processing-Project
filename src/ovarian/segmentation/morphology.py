"""Binary morphology to clean threshold masks.

With A the binary image and B a structuring element (SE; here a disk of radius r):
  erosion    A (-) B = { z : B shifted to z fits entirely inside A }   -> shrinks, removes
                                                                         objects smaller than B
  dilation   A (+) B = { z : B shifted to z hits A }                   -> grows, bridges gaps
  opening    A o B = (A (-) B) (+) B   erosion then dilation: removes specks / thin spurs
                                       smaller than B, keeps the shape of larger objects
  closing    A . B = (A (+) B) (-) B   dilation then erosion: fills small gaps / holes and
                                       smooths concave notches, keeps object size
Opening and closing are idempotent (applying twice = once) and are duals of each other.

For a speckle-segmentation task, OPENING removes the false "dark specks" created by speckle
minima, CLOSING repairs the ragged cyst walls, HOLE FILLING removes bright speckle inside a
cyst, and an AREA filter removes what is too small to be a follicle.

``erode_numpy`` / ``dilate_numpy`` are minimal own implementations (window min / max), used to
show the definitions and verified against OpenCV in the Phase 3 script.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def erode_numpy(a: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Erosion = minimum over the SE footprint. Outside the image counts as foreground
    (OpenCV's default), so objects touching the border are not eaten from outside."""
    r0, r1 = se.shape[0] // 2, se.shape[1] // 2
    p = np.pad(a > 0, ((r0, r0), (r1, r1)), constant_values=True)
    w = sliding_window_view(p, se.shape)
    return (np.all(w | (se == 0), axis=(-2, -1)) * 255).astype(np.uint8)


def dilate_numpy(a: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Dilation = maximum over the (reflected) SE footprint; symmetric disks need no reflection."""
    r0, r1 = se.shape[0] // 2, se.shape[1] // 2
    p = np.pad(a > 0, ((r0, r0), (r1, r1)), constant_values=False)
    w = sliding_window_view(p, se.shape)
    return (np.any(w & (se > 0), axis=(-2, -1)) * 255).astype(np.uint8)


def fill_holes(m: np.ndarray) -> np.ndarray:
    """Fill every hole (background region not connected to the image border)."""
    contours, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


def area_filter(m: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[lab] * 255).astype(np.uint8)


def clean_mask(m: np.ndarray, open_r: int = 2, close_r: int = 1, fill: bool = True) -> dict:
    """Mask-level cleaning BEFORE the watershed; every stage is returned for figures/ablation."""
    st = {"threshold": m}
    x = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(open_r)) if open_r > 0 else m
    st["opened"] = x
    x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, disk(close_r)) if close_r > 0 else x
    st["closed"] = x
    x = fill_holes(x) if fill else x
    st["filled"] = x
    return st


def filter_objects(labels: np.ndarray, roi: np.ndarray, min_area: int = 30,
                   remove_border: bool = True, margin: int = 3,
                   max_border_frac: float = 0.0) -> np.ndarray:
    """Object-level filters AFTER the watershed (per labelled object, not per blob):

    * border rule: drop objects touching the ROI (scan-sector) border. A follicle/cyst is
      enclosed by tissue on all sides; dark regions open to the border are background or
      acoustic shadow. Applied per OBJECT because on real images a cyst is often joined to
      dark tissue strands that reach the border; the watershed first separates the cyst
      (its own distance-map hill) from those strands, so only the strands are removed.
      ``max_border_frac`` = 0 drops any object that touches the border; > 0 drops an object
      only if more than that fraction of its outline lies on the border, so a cyst whose
      wall coincides with the edge of the fan for a short stretch is kept.
    * area rule: drop objects smaller than ``min_area`` pixels (speckle-sized).
    """
    out = labels.copy()
    if remove_border and out.max() > 0:
        # borderValue=0: pixels OUTSIDE the image count as background, so where the sector reaches
        # the image edge that edge is also part of the border band (OpenCV default would not do this)
        border = (roi > 0) & (cv2.erode(roi, disk(margin), borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0)
        k = np.ones((3, 3), np.uint8)
        lab32 = out.astype(np.float32)
        outline = (cv2.erode(lab32, k) != lab32) & (out > 0)          # inner boundary pixels
        n_out = np.bincount(out[outline], minlength=out.max() + 1)
        n_brd = np.bincount(out[outline & border], minlength=out.max() + 1)
        frac = n_brd / np.maximum(n_out, 1)
        bad = np.nonzero(frac > max_border_frac)[0] if max_border_frac > 0 else np.nonzero(n_brd > 0)[0]
        if max_border_frac == 0:                                       # any touch, incl. interior
            bad = np.union1d(bad, np.unique(out[border]))
        out[np.isin(out, bad[bad > 0])] = 0
    if min_area > 0 and out.max() > 0:
        areas = np.bincount(out.ravel())
        small = np.nonzero(areas < min_area)[0]
        out[np.isin(out, small[small > 0])] = 0
    return out
