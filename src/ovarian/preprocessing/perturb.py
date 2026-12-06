"""Controlled image degradations ("challenging cases") applied to the RAW image.

They are applied before any processing, so Experiment A (raw) and Experiment B
(preprocessed) receive the same degraded scan. Each degradation imitates a real
acquisition problem. All are deterministic for a given seed.

  speckle      multiplicative noise I * n, n ~ Gamma(L, 1/L): mean 1, variance 1/L.
               This is the fully developed speckle intensity model with L "looks" (a lower
               L means stronger speckle), smoothed slightly (sigma 0.7 px) so the grains are
               not single pixels, like real speckle.
  blur         Gaussian blur with sigma = s * (image short side / 256), so the blur is the
               same on the 256 px network grid for every image size (defocus, poor
               lateral resolution).
  low_contrast I' = m + c (I - m), m = image mean, c < 1 (gain set too low, washed-out
               screen photo).
  illumination I' = I * exp(-k y / H): brightness decays with depth y (time-gain
               compensation set wrongly, the deep tissue is too dark).
  low_res      downsample by factor f (INTER_AREA), then upsample back (INTER_LINEAR):
               loss of resolution, as in a small or recompressed image.

Two severities are fixed in LEVELS before the experiment ("moderate", "severe").
"""
from __future__ import annotations

import cv2
import numpy as np

LEVELS: dict[str, dict[str, float]] = {
    "speckle": {"moderate": 4.0, "severe": 1.5},        # looks L
    "blur": {"moderate": 1.5, "severe": 3.0},           # sigma on the 256 px grid
    "low_contrast": {"moderate": 0.5, "severe": 0.25},  # contrast factor c
    "illumination": {"moderate": 1.0, "severe": 2.0},   # attenuation k (bottom = e^-k)
    "low_res": {"moderate": 0.5, "severe": 0.25},       # scale factor f
}


def _split_alpha(img: np.ndarray):
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3], img[:, :, 3:]
    return img, None


def perturb(img: np.ndarray, kind: str, value: float, seed: int = 0) -> np.ndarray:
    """Degrade a uint8 image (grey, BGR or BGRA). Returns uint8 of the same shape."""
    if kind == "none":
        return img
    rgb, alpha = _split_alpha(img)
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    if kind == "speckle":
        rng = np.random.default_rng(seed)
        n = rng.gamma(value, 1.0 / value, size=(h, w)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.7)
        n /= n.mean()
        x = x * (n[..., None] if x.ndim == 3 else n)
    elif kind == "blur":
        x = cv2.GaussianBlur(x, (0, 0), value * min(h, w) / 256.0)
    elif kind == "low_contrast":
        x = x.mean() + value * (x - x.mean())
    elif kind == "illumination":
        g = np.exp(-value * np.arange(h, dtype=np.float32) / h)[:, None]
        x = x * (g[..., None] if x.ndim == 3 else g)
    elif kind == "low_res":
        small = cv2.resize(x, (max(1, round(w * value)), max(1, round(h * value))),
                           interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(kind)
    out = np.clip(x, 0, 255).astype(np.uint8)
    return np.concatenate([out, alpha], axis=2) if alpha is not None else out


def conditions() -> list[tuple[str, str, float]]:
    """[(kind, level, value)] incl. the clean condition, in a fixed order."""
    out = [("none", "clean", 0.0)]
    for k, lv in LEVELS.items():
        out += [(k, name, v) for name, v in lv.items()]
    return out
