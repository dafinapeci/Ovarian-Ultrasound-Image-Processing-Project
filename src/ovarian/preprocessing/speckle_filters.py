"""Spatial-domain speckle filters. All take and return uint8 grey images.

SPECKLE MODEL. Ultrasound speckle comes from the interference of echoes from many
sub-resolution scatterers. It is commonly modelled as MULTIPLICATIVE noise:
        g(x) = f(x) * n(x),   E[n] = 1,   Var[n] = C_u^2
so the noise standard deviation grows with the local brightness (sigma_g = C_u * f).
This is why plain linear smoothing is a poor fit: one fixed kernel either leaves speckle in
bright tissue or blurs the dark-bright boundaries of follicles and cysts.

  gaussian   linear low-pass baseline (shows what NOT to do: edges blur)
  median     non-linear order statistic; removes impulse-like outliers, keeps step edges
  bilateral  weights neighbours by spatial distance AND grey-level difference
  lee        adaptive (own implementation): smooth where local statistics look like pure
             speckle, keep the pixel where local variance is higher (an edge / structure)
  frost      adaptive exponential kernel (own implementation): kernel narrows near edges
  nlm        non-local means: averages pixels whose surrounding PATCHES look alike
"""
from __future__ import annotations

import cv2
import numpy as np

EPS = 1e-6


def gaussian(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def median(img: np.ndarray, k: int = 5) -> np.ndarray:
    return cv2.medianBlur(img, k)


def bilateral(img: np.ndarray, d: int = 7, sigma_color: float = 40, sigma_space: float = 5) -> np.ndarray:
    """w(p,q) = exp(-|p-q|^2 / 2 sigma_s^2) * exp(-(I_p - I_q)^2 / 2 sigma_c^2).
    Across an edge the grey-level term is ~0, so pixels on the other side do not contribute."""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def nlm(img: np.ndarray, h: float = 10, template: int = 7, search: int = 21) -> np.ndarray:
    return cv2.fastNlMeansDenoising(img, None, h, template, search)


def local_stats(g: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Local mean and variance in a win x win window using two box filters:
    var = E[g^2] - E[g]^2  (O(1) per pixel thanks to the integral-image box filter)."""
    mu = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    return mu, np.maximum(mu2 - mu * mu, 0)


def estimate_noise_cv2(g: np.ndarray, win: int = 7, min_mean: float = 0.08) -> float:
    """Estimate C_u^2 (squared speckle coefficient of variation) from the image itself.

    In homogeneous speckle C_i^2 = var/mean^2 equals C_u^2; at edges it is larger. Most
    windows of an ultrasound image are homogeneous tissue, so the MEDIAN of C_i^2 over
    tissue windows (mean > min_mean, i.e. not the black background where the ratio is
    unstable) is a robust estimate of C_u^2.
    """
    mu, var = local_stats(g, win)
    ci2 = var / (mu * mu + EPS)
    sel = mu > min_mean
    return float(np.median(ci2[sel])) if sel.any() else float(np.median(ci2))


def lee(img: np.ndarray, win: int = 7, cu2: float | None = None) -> np.ndarray:
    """Lee (1980) filter:  f_hat = mu + W (g - mu),  W = 1 - C_u^2 / C_i^2  (clipped to [0,1]).

      * homogeneous speckle: C_i^2 ~ C_u^2 -> W ~ 0 -> output = local mean (smoothing)
      * edge / structure:     C_i^2 >> C_u^2 -> W ~ 1 -> output = original pixel (kept)
    """
    g = img.astype(np.float32) / 255.0
    mu, var = local_stats(g, win)
    ci2 = var / (mu * mu + EPS)
    if cu2 is None:
        cu2 = estimate_noise_cv2(g, win)
    w = np.clip(1.0 - cu2 / (ci2 + EPS), 0.0, 1.0)
    out = mu + w * (g - mu)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def frost(img: np.ndarray, win: int = 5, damping: float = 2.0) -> np.ndarray:
    """Frost (1982) filter: weighted mean with an ADAPTIVE exponential kernel

        f_hat(p) = sum_q m(q) g(q) / sum_q m(q),   m(q) = exp(-K * C_i^2(p) * |p - q|)

    with K = damping / C_u^2 (normalising by the noise level makes K dimensionless).
    Homogeneous region: C_i^2 ~ C_u^2 -> broad kernel (strong smoothing).
    Near an edge:      C_i^2 large   -> kernel collapses onto the centre pixel (edge kept).
    """
    g = img.astype(np.float32) / 255.0
    mu, var = local_stats(g, win)
    ci2 = var / (mu * mu + EPS)
    cu2 = estimate_noise_cv2(g, win)
    k = damping * ci2 / (cu2 + EPS)
    r = win // 2
    gp = cv2.copyMakeBorder(g, r, r, r, r, cv2.BORDER_REFLECT)
    num = np.zeros_like(g)
    den = np.zeros_like(g)
    H, W = g.shape
    for dy in range(-r, r + 1):                  # loop over the win*win neighbour offsets,
        for dx in range(-r, r + 1):              # each step is a whole-image vector operation
            m = np.exp(-k * np.hypot(dy, dx))
            num += m * gp[r + dy:r + dy + H, r + dx:r + dx + W]
            den += m
    return np.clip(num / den * 255.0 + 0.5, 0, 255).astype(np.uint8)


# Registry used by the study scripts: name -> (function, list of parameter dicts to sweep)
# Grids span from "too weak" to "too strong" so the optimum is inside the range, not at an end.
FILTERS = {
    "gaussian":  (gaussian,  [{"sigma": s} for s in (0.8, 1.5, 2.5, 3.5)]),
    "median":    (median,    [{"k": k} for k in (3, 5, 7, 9, 11)]),
    "bilateral": (bilateral, [{"d": d, "sigma_color": c, "sigma_space": d / 2}
                              for d in (7, 11) for c in (40, 80, 120, 180)]),
    "lee":       (lee,       [{"win": w} for w in (3, 5, 7, 9, 11, 13, 15, 17, 21, 25)]),
    "frost":     (frost,     [{"win": w, "damping": d} for w in (5, 7, 9) for d in (0.1, 0.25, 0.5, 1.0)]),
    "nlm":       (nlm,       [{"h": h} for h in (20, 35, 50, 70)]),
}
