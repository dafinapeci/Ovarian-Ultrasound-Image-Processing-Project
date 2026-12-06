"""Step 0 of preprocessing: bring images from different sources into one common format.

The two data sources differ in colour handling, resolution and aspect ratio (Phase 1, §4).
Before any enhancement, every image is therefore:
  1. converted to a single grey channel,
  2. cleaned of COLOURED annotations (cyan/yellow calipers, coloured text) by inpainting,
  3. resized with its aspect ratio preserved and padded to a square ("letterbox").
A binary mask of the actual scan area ("sector mask") is also computed, so quality metrics
and later segmentation ignore the black background and the padding.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    """BGR/BGRA/grey -> uint8 grey, using ITU-R BT.601 luma: Y = 0.299R + 0.587G + 0.114B."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def color_annotation_mask(img: np.ndarray, chroma_thr: int = 25, dilate_px: int = 1) -> np.ndarray:
    """Pixels whose colour channels differ strongly = overlay graphics, not ultrasound data.

    B-mode ultrasound is grey (R = G = B up to JPEG noise), so the per-pixel channel spread
    max(R,G,B) - min(R,G,B) is ~0 on real data and large on coloured overlays. The mask is
    dilated by one pixel to also cover the anti-aliased edges of the graphics.
    """
    if img.ndim == 2:
        return np.zeros(img.shape, np.uint8)
    bgr = img[:, :, :3].astype(np.int16)
    mask = ((bgr.max(axis=2) - bgr.min(axis=2)) > chroma_thr).astype(np.uint8) * 255
    if dilate_px:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, k)
    return mask


def remove_color_annotations(img: np.ndarray, chroma_thr: int = 25,
                             max_fraction: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Grey image with coloured overlays filled in by Telea inpainting (fast marching).

    Telea's method fills the masked pixels from the boundary inwards, each new pixel being a
    weighted average of known neighbours. Safety rule: if more than ``max_fraction`` of the
    image is "coloured" (e.g. the blue-tinted phone photos of the Normal class), the colour
    is a global tint rather than an overlay, and nothing is inpainted.
    """
    gray = to_gray(img)
    mask = color_annotation_mask(img, chroma_thr)
    if mask.mean() / 255 > max_fraction or not mask.any():
        return gray, np.zeros_like(mask)
    return cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA), mask


def letterbox(gray: np.ndarray, size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Scale the longer side to ``size`` (area interpolation), centre, pad with black.

    Area interpolation averages all source pixels covered by a target pixel, i.e. it acts
    as an anti-aliasing low-pass filter when shrinking (plain nearest/bilinear would alias
    the high-frequency speckle). Returns the padded image and a mask of the valid area.
    """
    h, w = gray.shape
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    small = cv2.resize(gray, (nw, nh), interpolation=interp)
    out = np.zeros((size, size), np.uint8)
    valid = np.zeros((size, size), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    valid[y0:y0 + nh, x0:x0 + nw] = 255
    return out, valid


def sector_mask(gray: np.ndarray, thr: int = 8, close_px: int = 7) -> np.ndarray:
    """Mask of the ultrasound field of view (the bright fan), excluding black background.

    threshold -> morphological closing (fills dark cysts INSIDE the fan, which are also
    near-black) -> largest connected component -> hole filling.
    """
    m = (cv2.GaussianBlur(gray, (5, 5), 0) > thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.full_like(gray, 255)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == biggest).astype(np.uint8)
    # fill holes: draw the outer contour of the component as a filled polygon
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def center_crop_square(a: np.ndarray) -> np.ndarray:
    """Largest centred square. Used by the Phase 5 confound control: letterboxing adds black
    bars whose size depends on the SOURCE's image format (Phase 4: padding fraction alone
    nearly identifies the source), a centre crop removes that cue at the cost of the image
    margins."""
    h, w = a.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return a[y0:y0 + s, x0:x0 + s]


def standardize(img: np.ndarray, size: int = 256, inpaint_overlays: bool = True,
                geometry: str = "letterbox") -> dict:
    """Full step 0. Returns dict with 'gray' (letterboxed), 'valid', 'sector', 'overlay'.
    geometry: 'letterbox' (keep the whole image, pad) or 'center_crop' (no padding)."""
    if geometry == "center_crop":
        img = center_crop_square(img)
    if inpaint_overlays:
        gray, overlay = remove_color_annotations(img)
    else:
        gray, overlay = to_gray(img), np.zeros(img.shape[:2], np.uint8)
    lb, valid = letterbox(gray, size)
    ov, _ = letterbox(overlay, size)
    sector = cv2.bitwise_and(sector_mask(lb), valid)
    return {"gray": lb, "valid": valid, "sector": sector, "overlay": (ov > 0).astype(np.uint8) * 255}
