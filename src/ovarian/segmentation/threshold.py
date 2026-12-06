"""Thresholding: separate dark (anechoic: follicles, cysts) from brighter tissue.

  otsu_threshold   own implementation of Otsu (1979), verified against OpenCV.
                   For every candidate t the histogram splits into class 0 (<= t) and
                   class 1 (> t) with probabilities w0, w1 and means mu0, mu1. Otsu picks
                       t* = argmax_t  sigma_B^2(t) = w0(t) w1(t) [mu0(t) - mu1(t)]^2
                   (between-class variance). Equivalent to minimising within-class variance,
                   because sigma_total^2 = sigma_W^2 + sigma_B^2 is constant. Closed form via
                   cumulative sums: w0 = P(t), mu0 = m(t)/P(t), with m(t) = sum_{i<=t} i p_i:
                       sigma_B^2(t) = (mu_T P(t) - m(t))^2 / (P(t) (1 - P(t)))
                   O(256) after the histogram - no iteration over pixels.
  adaptive         local mean threshold (alternative): pixel is dark if it is C levels below
                   the Gaussian-weighted mean of its block x block neighbourhood.
  multiotsu        3-class Otsu (anechoic / stroma / bright); the darkest class is "cyst".

All functions return a uint8 0/255 mask of DARK pixels restricted to ``roi``.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_multiotsu


def otsu_threshold(img: np.ndarray, roi: np.ndarray | None = None) -> int:
    vals = img[roi > 0] if roi is not None else img.ravel()
    p = np.bincount(vals, minlength=256).astype(np.float64)
    p /= p.sum()
    P = np.cumsum(p)                       # w0(t)
    m = np.cumsum(p * np.arange(256))      # cumulative mean
    mu_t = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb2 = (mu_t * P - m) ** 2 / (P * (1 - P))
    sb2 = np.nan_to_num(sb2, nan=0.0, posinf=0.0)
    return int(np.argmax(sb2))


def otsu(img: np.ndarray, roi: np.ndarray) -> np.ndarray:
    t = otsu_threshold(img, roi)
    return (((img <= t) & (roi > 0)) * 255).astype(np.uint8)


def adaptive(img: np.ndarray, roi: np.ndarray, block: int = 51, c: float = 10) -> np.ndarray:
    m = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c)
    return cv2.bitwise_and(m, roi)


def multiotsu(img: np.ndarray, roi: np.ndarray, classes: int = 3) -> np.ndarray:
    vals = img[roi > 0]
    t = threshold_multiotsu(vals, classes=classes)[0]
    return (((img <= t) & (roi > 0)) * 255).astype(np.uint8)


METHODS = {"otsu": otsu, "adaptive": adaptive, "multiotsu": multiotsu}
