"""Image-quality metrics for Phase 2. Every metric is defined here so the report can quote
the exact formula. Images are uint8; metrics work on float values in [0, 1].

FULL-REFERENCE (need the clean image -> only on the synthetic phantom)
  psnr   10 log10(1 / MSE)                                    [dB, higher = closer to clean]
  ssim   Wang et al. 2004: luminance x contrast x structure   [0..1, higher = better]
  epi    edge preservation index (Sattar et al. 1997): correlation between the high-pass
         (Laplacian) content of the clean image and of the filtered image   [<=1, higher]

NO-REFERENCE (usable on real ultrasound)
  ssi    speckle suppression index (Shamsoddini & Trinder 2010):
         (sigma_f / mu_f) / (sigma_g / mu_g) inside the scan sector  [<1 = speckle reduced]
  mpi    mean preservation index mu_f / mu_g  (~1 = brightness not shifted)
  entropy        Shannon entropy of the grey-level histogram [bits]
  rms_contrast   standard deviation of grey levels (inside a mask)
  cnr    contrast-to-noise ratio between two regions:
         |mu_A - mu_B| / sqrt(sigma_A^2 + sigma_B^2)
  depth_nonuniformity  CV of the mean stroma brightness across 8 depth bands
         (0 = equally bright at every depth)

TASK-BASED (phantom, links Phase 2 to Phase 3)
  otsu_dice  Dice overlap 2|P n G| / (|P| + |G|) between the true cysts G and the dark
             class P of a single global Otsu threshold inside the ovary
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def _f(img):
    return img.astype(np.float64) / 255.0


def psnr(ref: np.ndarray, img: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (_f(ref) - _f(img)) ** 2
    mse = d[mask > 0].mean() if mask is not None else d.mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    return float(structural_similarity(ref, img, data_range=255))


def epi(ref: np.ndarray, img: np.ndarray, mask: np.ndarray | None = None) -> float:
    lr = cv2.Laplacian(_f(ref), cv2.CV_64F, ksize=3)
    li = cv2.Laplacian(_f(img), cv2.CV_64F, ksize=3)
    if mask is not None:
        lr, li = lr[mask > 0], li[mask > 0]
    a, b = lr - lr.mean(), li - li.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def cv_region(img: np.ndarray, mask: np.ndarray) -> float:
    v = _f(img)[mask > 0]
    return float(v.std() / (v.mean() + 1e-9))


def ssi(original: np.ndarray, filtered: np.ndarray, mask: np.ndarray) -> float:
    return cv_region(filtered, mask) / (cv_region(original, mask) + 1e-9)


def mpi(original: np.ndarray, filtered: np.ndarray, mask: np.ndarray) -> float:
    return float(_f(filtered)[mask > 0].mean() / (_f(original)[mask > 0].mean() + 1e-9))


def entropy(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    v = img[mask > 0] if mask is not None else img.ravel()
    p = np.bincount(v, minlength=256) / max(v.size, 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def rms_contrast(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    v = _f(img)[mask > 0] if mask is not None else _f(img).ravel()
    return float(v.std())


def cnr(img: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a, b = _f(img)[mask_a > 0], _f(img)[mask_b > 0]
    return float(abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var() + 1e-12))


def depth_nonuniformity(img: np.ndarray, mask: np.ndarray, bands: int = 8, min_px: int = 50) -> float:
    """Split rows into ``bands`` horizontal strips; CV of the mean brightness of ``mask``
    pixels per strip. Measures how strongly brightness depends on depth (attenuation)."""
    rows = np.array_split(np.arange(img.shape[0]), bands)
    means = [_f(img)[r][mask[r] > 0].mean() for r in rows if (mask[r] > 0).sum() >= min_px]
    means = np.array(means)
    return float(means.std() / (means.mean() + 1e-9)) if len(means) > 1 else 0.0


def otsu_dice(img: np.ndarray, cyst_mask: np.ndarray, roi: np.ndarray) -> float:
    """Threshold the ROI with Otsu's method, call the dark class 'cyst', clean it with a 3x3
    opening, and compare with ground truth. Otsu picks the threshold t that maximises the
    between-class variance  w0(t) w1(t) [mu0(t) - mu1(t)]^2  of the ROI histogram."""
    vals = img[roi > 0]
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pred = ((img <= t) & (roi > 0)).astype(np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    g = cyst_mask > 0
    p = pred > 0
    return float(2 * (p & g).sum() / (p.sum() + g.sum() + 1e-9))
