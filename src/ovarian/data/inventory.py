"""Build a per-image inventory table of the raw data.

For every image file we record: source, class, size on disk, resolution, number of
channels, whether a 3-channel file contains colour (annotations), basic intensity
statistics and an MD5 checksum of the file bytes (exact-duplicate detection). The table is
the basis for the "Datasets and preparation" section of the report (guideline §6).

Image identifiers have the form 'source/folder/file.jpg', e.g. 'borna/PCO/PCO_12.jpg'.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import image_path
from ..utils import imread_any


def list_images(cfg: dict) -> pd.DataFrame:
    """One row per image of the active class list. Non-image files (desktop.ini) are skipped."""
    exts = {e.lower() for e in cfg["image_extensions"]}
    rows = []
    for label, c in enumerate(cfg["active_classes"]):
        class_dir = cfg["sources"][c["source"]] / c["folder"]
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_dir}")
        for p in sorted(class_dir.iterdir()):
            if p.suffix.lower() in exts:
                rows.append({"rel_path": f"{c['source']}/{c['folder']}/{p.name}",
                             "source": c["source"], "label": label, "class_name": c["name"]})
    return pd.DataFrame(rows)


def describe_image(path: Path) -> dict:
    """Decode one image and compute descriptive statistics."""
    raw = path.read_bytes()
    out = {"file_kb": len(raw) / 1024, "md5": hashlib.md5(raw).hexdigest()}

    img = imread_any(path)
    if img is None:
        out.update(readable=False)
        return out

    h, w = img.shape[:2]
    c = 1 if img.ndim == 2 else img.shape[2]
    out.update(readable=True, width=w, height=h, channels=c, aspect=w / h)

    if c >= 3:
        bgr = img[:, :, :3].astype(np.int16)
        # Max difference between colour channels per pixel. A grey image stored as RGB has
        # ~0 everywhere (JPEG noise gives a few levels); coloured overlays give large values.
        chroma = bgr.max(axis=2) - bgr.min(axis=2)
        out["colored_pixel_frac"] = float((chroma > 25).mean())
        gray = 0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]   # ITU-R BT.601
    else:
        out["colored_pixel_frac"] = 0.0
        gray = img.astype(np.float32)

    out["mean_intensity"] = float(gray.mean())
    out["std_intensity"] = float(gray.std())          # global (RMS) contrast
    out["dark_frac"] = float((gray < 10).mean())       # black background outside the scan sector
    return out


def build_inventory(cfg: dict) -> pd.DataFrame:
    df = list_images(cfg)
    stats = [describe_image(image_path(cfg, rp)) for rp in tqdm(df["rel_path"], desc="Reading images")]
    return pd.concat([df, pd.DataFrame(stats)], axis=1)
