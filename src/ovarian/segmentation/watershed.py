"""Watershed splitting of touching follicles / cysts.

IDEA (Beucher & Lantuejoul 1979; Meyer 1994). Treat an image as a relief and flood it from
chosen sources ("markers"). Where floods from two different markers would meet, a dam is
built: these dams are the watershed lines and become the boundaries between objects.

MARKER-CONTROLLED version used here (plain watershed on every local minimum would
over-segment the speckle):
  1. Euclidean DISTANCE TRANSFORM of the binary mask: D(p) = distance from p to the nearest
     background pixel. Each round follicle becomes a "hill" whose top is its centre and
     whose height is its radius. Two touching follicles form two hills joined by a saddle
     at the narrow "neck" between them.
  2. MARKERS = regional maxima of D with DYNAMIC >= h (h-maxima transform): a peak counts
     only if it rises at least h pixels above the saddle that connects it to a higher peak.
     For two touching disks of radius r with neck half-width w, the smaller hill has dynamic
     r - w, so they are split if r - w >= h. Small h -> more splits (risk: one irregular cyst
     cut into pieces); large h -> fewer splits (risk: touching follicles stay merged).
  3. FLOOD the relief:
       distance watershed  relief = -D        -> boundaries at geometric necks
       gradient watershed  relief = |grad I|  -> boundaries on intensity ridges (e.g. a
                                                 bright septum or a residual follicle wall)
     Flooding is restricted to the mask, so only the foreground is partitioned.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import label
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from .edges import sobel_magnitude


def distance_map(mask: np.ndarray, smooth: float = 1.0) -> np.ndarray:
    d = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    return cv2.GaussianBlur(d, (0, 0), smooth) if smooth > 0 else d


def markers_hmax(dist: np.ndarray, h: float) -> np.ndarray:
    peaks = h_maxima(dist, h) > 0
    return label(peaks, connectivity=2)


def markers_relative(dist: np.ndarray, alpha: float) -> np.ndarray:
    """SCALE-INVARIANT markers: h-maxima of log(D) with h = -log(1 - alpha).

    A fixed h cannot fit both a 5-px follicle and a 40-px cyst: a small h cuts irregular large
    cysts into pieces, a large h never separates small touching follicles. We want a SHAPE
    rule instead: a peak of height D_p (its inscribed radius) is its own object if the saddle
    (neck half-width) w joining it to a higher peak satisfies   w <= (1 - alpha) * D_p,
    i.e. the neck is clearly narrower than the object itself, whatever its size.
    Taking logs turns this ratio into a difference:
          log D_p - log w >= -log(1 - alpha)
    which is exactly the h-maxima test applied to log(D) with h = -log(1 - alpha). Each peak is
    judged against ITS OWN height, so a small dark strand attached to a big cyst still gets its
    own marker (and can then be removed by the border rule without taking the cyst with it).
    """
    fg = dist > 0
    floor = np.log(0.5)
    logd = np.full(dist.shape, floor - 1.0, np.float64)
    logd[fg] = np.log(np.maximum(dist[fg], 0.5))
    peaks = h_maxima(logd, -np.log(1.0 - alpha)) > 0
    return label(peaks & fg, connectivity=2)


def split(mask: np.ndarray, img: np.ndarray | None = None, method: str = "distance",
          h: float = 1.5, smooth: float = 1.0, alpha: float | None = None) -> dict:
    """Return dict(labels, dist, markers). method: 'none' | 'distance' | 'gradient'.
    If ``alpha`` is given, the scale-relative marker rule is used instead of a fixed h."""
    fg = mask > 0
    if method == "none" or not fg.any():
        return {"labels": label(fg, connectivity=2), "dist": None, "markers": None}
    dist = distance_map(mask, smooth)
    markers = markers_relative(dist, alpha) if alpha else markers_hmax(dist, h)
    # every connected component needs at least one marker (tiny blobs may have no h-peak)
    comp = label(fg, connectivity=2)
    missing = np.setdiff1d(np.unique(comp[fg]), np.unique(comp[markers > 0]))
    nxt = markers.max() + 1
    for c in missing:
        ys, xs = np.nonzero(comp == c)
        i = np.argmax(dist[ys, xs])
        markers[ys[i], xs[i]] = nxt
        nxt += 1
    relief = -dist if method == "distance" else sobel_magnitude(img, 1.0)
    labels = watershed(relief, markers, mask=fg)
    return {"labels": labels, "dist": dist, "markers": markers}
