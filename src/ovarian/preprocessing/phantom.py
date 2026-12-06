"""Synthetic ovary phantom with known ground truth + a physically motivated speckle model.

WHY: PSNR, SSIM and edge-preservation need a noise-free reference, which real ultrasound
never has. The phantom provides (a) the clean image, (b) a pixel-exact mask of every
follicle / cyst. (b) is reused in Phase 3 to measure segmentation IoU / Dice.

Phantom content (intensities = echogenicity, 0 = black, 1 = white)
  * background tissue 0.30 with a slow random texture (+-0.06)
  * ovary: ellipse of stroma 0.45 surrounded by a bright capsule 0.75
  * 4-12 anechoic follicles / cysts (0.03), radii 5-28 px, never overlapping
  * one "complex" cyst split by a bright septum (0.60) into two touching compartments
    (a deliberately hard case for the watershed in Phase 3)
  * a few small bright specks 0.9 (calcification-like)
  * DEPTH ATTENUATION and GAIN: ultrasound loses energy with depth (~0.5 dB/cm/MHz) and time-
    gain compensation only partly corrects it, so deep tissue looks darker. The phantom is
    multiplied by  gain * exp(-alpha * y / H)  with gain ~ U(0.6, 1.0) and alpha = 1.05 (the
    bottom row is ~35 % as bright as the top row). This is the non-uniform illumination that
    a GLOBAL threshold cannot handle and that CLAHE (local equalisation) is meant to fix.

Speckle model (fully developed speckle, e.g. Goodman 1975)
  The received echo at each pixel is the sum of many randomly phased scatterer echoes, so
  the complex signal z is circular Gaussian and its envelope |z| is RAYLEIGH distributed.
  The imaging point-spread function correlates neighbouring samples, giving speckle
  "grains" of finite size: we low-pass filter the complex field with an anisotropic
  Gaussian (lateral resolution worse than axial -> grains wider than tall).
      env  = |G_sigma * z|  /  mean        (Rayleigh, mean 1, CV ~ 0.52)
      g    = f * (1 + s (env - 1))         s = speckle strength (1 = fully developed)
"""
from __future__ import annotations

import cv2
import numpy as np


def _ellipse_mask(shape, center, axes, angle):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(center[0]), int(center[1])), (int(axes[0]), int(axes[1])), angle, 0, 360, 1, -1)
    return m.astype(bool)


def make_phantom(size: int = 256, seed: int = 0, attenuation: float = 1.05
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (clean float32 image in [0,1], instance label map of cysts, ovary mask)."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), 12)
    tex = 0.06 * tex / (np.abs(tex).max() + 1e-6)
    f = 0.30 + tex

    c = (size / 2 + rng.uniform(-10, 10), size / 2 + rng.uniform(-10, 10))
    ax = (rng.uniform(0.33, 0.42) * size, rng.uniform(0.25, 0.33) * size)
    ang = rng.uniform(-20, 20)
    ovary = _ellipse_mask(f.shape, c, ax, ang)
    capsule = ovary & ~_ellipse_mask(f.shape, c, (ax[0] - 4, ax[1] - 4), ang)
    f[ovary] = 0.45 + tex[ovary]
    f[capsule] = 0.75

    labels = np.zeros((size, size), np.int32)
    inner = _ellipse_mask(f.shape, c, (ax[0] - 10, ax[1] - 10), ang)
    occupied = ~inner
    n_target = rng.integers(4, 13)
    k = 0
    for _ in range(400):                           # rejection sampling of non-overlapping cysts
        if k >= n_target:
            break
        r = rng.uniform(5, 28)
        e = (r * rng.uniform(0.75, 1.0), r)
        p = (rng.uniform(0, size), rng.uniform(0, size))
        m = _ellipse_mask(f.shape, p, e, rng.uniform(0, 180))
        grown = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        if m.sum() < 30 or (grown & occupied).any():
            continue
        k += 1
        labels[m] = k
        occupied |= grown

    # complex cyst: one of the larger cysts gets a septum -> two compartments
    sizes = np.bincount(labels.ravel())[1:]
    if len(sizes) and sizes.max() > 600:
        big = int(np.argmax(sizes)) + 1
        ys, xs = np.nonzero(labels == big)
        cy, cx = ys.mean(), xs.mean()
        sep = np.zeros_like(labels, np.uint8)
        t = rng.uniform(0, np.pi)
        L = 60
        cv2.line(sep, (int(cx - L * np.cos(t)), int(cy - L * np.sin(t))),
                 (int(cx + L * np.cos(t)), int(cy + L * np.sin(t))), 1, 2)
        septum = (sep > 0) & (labels == big)
        labels[septum] = 0
        # split the remaining pixels of 'big' into two instances
        n, comp = cv2.connectedComponents((labels == big).astype(np.uint8), connectivity=4)
        for j in range(2, n):
            labels[comp == j] = labels.max() + 1
        f[septum] = 0.60

    f[labels > 0] = 0.03
    for _ in range(rng.integers(2, 6)):            # bright specks inside the ovary stroma
        ys, xs = np.nonzero(inner & (labels == 0))
        i = rng.integers(len(ys))
        cv2.circle(f, (int(xs[i]), int(ys[i])), 2, 0.9, -1)
    gain = rng.uniform(0.6, 1.0)
    depth = np.exp(-attenuation * np.arange(size) / size)[:, None]
    f = f * gain * depth
    return np.clip(f, 0, 1).astype(np.float32), labels, ovary


def add_speckle(clean: np.ndarray, strength: float = 1.0, sigma_axial: float = 1.0,
                sigma_lateral: float = 2.0, seed: int = 0) -> np.ndarray:
    """Multiplicative, spatially correlated Rayleigh speckle (see module docstring)."""
    rng = np.random.default_rng(seed + 10_000)
    zr = rng.normal(size=clean.shape).astype(np.float32)
    zi = rng.normal(size=clean.shape).astype(np.float32)
    # sigmaX = lateral (columns), sigmaY = axial (rows)
    zr = cv2.GaussianBlur(zr, (0, 0), sigmaX=sigma_lateral, sigmaY=sigma_axial)
    zi = cv2.GaussianBlur(zi, (0, 0), sigmaX=sigma_lateral, sigmaY=sigma_axial)
    env = np.sqrt(zr ** 2 + zi ** 2)
    env /= env.mean()
    return np.clip(clean * (1 + strength * (env - 1)), 0, 1).astype(np.float32)


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)


def make_pcos_phantom(size: int = 256, seed: int = 0, attenuation: float = 1.05
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCOS-like phantom: 10-18 small follicles (radius 4-9 px) in a ring along the ovary
    periphery ("string of pearls") around a brighter central stroma. Neighbouring follicles
    TOUCH or are separated by a wall of only 1 px, which speckle + smoothing erase, so a
    plain threshold merges them. This is the case the WATERSHED step must solve.

    Ground truth: each follicle is one instance; where two disks would overlap, pixels go to
    the nearer centre (Voronoi split), so touching instances share a boundary.
    """
    rng = np.random.default_rng(seed + 50_000)
    tex = cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), 12)
    tex = 0.06 * tex / (np.abs(tex).max() + 1e-6)
    f = 0.30 + tex
    c = np.array([size / 2 + rng.uniform(-8, 8), size / 2 + rng.uniform(-8, 8)])
    ax = (rng.uniform(0.32, 0.38) * size, rng.uniform(0.24, 0.30) * size)
    ang = rng.uniform(-20, 20)
    ovary = _ellipse_mask(f.shape, c, ax, ang)
    capsule = ovary & ~_ellipse_mask(f.shape, c, (ax[0] - 4, ax[1] - 4), ang)
    central = _ellipse_mask(f.shape, c, (ax[0] * 0.55, ax[1] * 0.55), ang)
    f[ovary] = 0.45 + tex[ovary]
    f[central] = 0.58 + tex[central]                 # hyperechoic central stroma (PCOS sign)
    f[capsule] = 0.75

    # follicle centres along an ellipse at ~75 % of the ovary radius, walking around it
    ring_a, ring_b = ax[0] * 0.74, ax[1] * 0.70
    th = np.deg2rad(ang)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    centres, radii = [], []
    t = rng.uniform(0, 2 * np.pi)
    t_end = t + 2 * np.pi * rng.uniform(0.75, 0.95)     # leave a gap in the ring
    r_prev = None
    while t < t_end and len(centres) < 18:
        r = rng.uniform(4, 9)
        pos = c + rot @ np.array([ring_a * np.cos(t), ring_b * np.sin(t)])
        if r_prev is not None:
            # step along the ring so the distance to the previous centre is r_prev + r - overlap
            gap = rng.uniform(-2.0, 1.0)               # <0: disks overlap (touch); 1: 1-px wall
            target = r_prev + r + gap
            # advance t until the chord length reaches the target distance
            while True:
                t += 0.01
                pos = c + rot @ np.array([ring_a * np.cos(t), ring_b * np.sin(t)])
                if np.linalg.norm(pos - centres[-1]) >= target or t >= t_end:
                    break
            if t >= t_end:
                break
        centres.append(pos); radii.append(r); r_prev = r

    yy, xx = np.mgrid[0:size, 0:size]
    labels = np.zeros((size, size), np.int32)
    best = np.full((size, size), np.inf)
    for k, (p, r) in enumerate(zip(centres, radii), start=1):
        d = np.hypot(xx - p[0], yy - p[1])
        inside = (d <= r) & (d / r < best)             # nearer (relative) centre wins
        labels[inside] = k
        best[inside] = (d / r)[inside]
    # 1-px walls where the gap was positive are already background; where disks overlap the
    # Voronoi split leaves NO wall -> touching follicles
    f[labels > 0] = 0.03
    gain = rng.uniform(0.6, 1.0)
    f = f * gain * np.exp(-attenuation * np.arange(size) / size)[:, None]
    return np.clip(f, 0, 1).astype(np.float32), labels, ovary
