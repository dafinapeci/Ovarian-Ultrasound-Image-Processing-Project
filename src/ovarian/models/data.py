"""CNN input variants, an on-disk cache of them, and the PyTorch dataset.

Every variant is a 256 x 256 x 3 uint8 image computed ONCE per source image and cached as
PNG (outputs/cache/phase5/<variant>/<image id>.png), so all networks and seeds see exactly
the same pixels and training does not recompute the image processing every epoch.

  raw   channels [g, g, g], g = grey + letterbox only (no CLAHE, no filter, no masking).
        This is Experiment A. Letterboxing is the minimal geometric step needed to batch images
        of different sizes; it is applied identically in every variant.
  pre   channels [p, p, p], p = Phase 2 pipeline output (CLAHE -> Lee, outside sector = 0)
  seg   channels [p, p, m], m = Phase 3 segmentation mask (255 = follicle / cyst)

Variant options (configs/config.yaml -> phase5.variants) override the Phase 2 parameters:
geometry (letterbox | center_crop), point_op (clahe | he), filter (e.g. Lee 15x15).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from ..config import image_path
from ..preprocessing.pipeline import params_from_config, preprocess
from ..preprocessing.standardize import standardize
from ..segmentation.pipeline import segment

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_input(raw: np.ndarray, spec: dict, cfg: dict) -> np.ndarray:
    """Build one 256x256x3 uint8 network input for the variant ``spec``."""
    kind = spec["kind"]
    if kind == "raw":
        g = standardize(raw, cfg["preprocess"]["size"], inpaint_overlays=False,
                        geometry=spec.get("geometry", "letterbox"))["gray"]
        return np.dstack([g, g, g])
    p = params_from_config(cfg)
    for k in ("geometry", "point_op", "filter"):
        if k in spec:
            p[k] = spec[k]
    pre = preprocess(raw, p)["final"]
    if kind == "pre":
        return np.dstack([pre, pre, pre])
    if kind == "seg":
        ps = params_from_config(cfg, for_segmentation=True)
        if "geometry" in spec:
            ps["geometry"] = spec["geometry"]
        pp = preprocess(raw, ps)
        mask = ((segment(pp["final"], pp["sector"], cfg["segmentation"])["labels"] > 0) * 255).astype(np.uint8)
        return np.dstack([pre, pre, mask])
    raise ValueError(kind)


def cache_path(cfg: dict, variant: str, rel_path: str) -> Path:
    safe = rel_path.replace("/", "__").rsplit(".", 1)[0] + ".png"
    return cfg["paths"]["outputs"] / "cache" / "phase5" / variant / safe


class UltrasoundDataset(Dataset):
    """Reads cached variant images; returns (tensor 3xHxW float, label, row index)."""

    def __init__(self, df: pd.DataFrame, cfg: dict, variant: str, train: bool, size: int = 224):
        self.df = df.reset_index(drop=True)
        self.paths = [cache_path(cfg, variant, p) for p in self.df["rel_path"]]
        self.labels = self.df["label"].to_numpy()
        # mask channel (variant 'seg') must not receive intensity jitter
        self.has_mask = cfg["phase5"]["variants"][variant]["kind"] == "seg"
        geo = [T.Resize((size, size), antialias=True)]
        if train:
            # Mild, anatomically plausible augmentation, identical for every variant:
            # mirror (probe orientation varies), small rotation / shift / zoom.
            geo += [T.RandomHorizontalFlip(0.5),
                    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1))]
        self.geo = T.Compose(geo)
        self.train = train
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        img = cv2.imread(str(self.paths[i]), cv2.IMREAD_COLOR)[:, :, ::-1].copy()   # BGR -> RGB
        x = torch.from_numpy(img).permute(2, 0, 1)                                   # uint8 3xHxW
        x = self.geo(x).float() / 255.0
        if self.train:
            # brightness / contrast jitter (+-10 %) on the image channels only
            a = 1 + (torch.rand(1) - 0.5) * 0.2
            b = (torch.rand(1) - 0.5) * 0.2
            n = 2 if self.has_mask else 3
            x[:n] = ((x[:n] - 0.5) * a + 0.5 + b).clamp(0, 1)
        return self.norm(x), int(self.labels[i]), i
