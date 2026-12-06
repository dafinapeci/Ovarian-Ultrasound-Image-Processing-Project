"""Inference helpers shared by the live demo and the robustness test.

A network input is built from a raw image with exactly the same code as the training cache
(`data.make_input`), then resized to 224 x 224 and normalised with the ImageNet mean / std,
exactly as `UltrasoundDataset` does for validation and test images. The prediction of a
"seed ensemble" is the mean of the softmax probabilities of the three seeds' checkpoints.
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision.transforms import v2 as T

from .data import IMAGENET_MEAN, IMAGENET_STD, make_input
from .nets import build_model


def to_tensor(rgb_u8: np.ndarray, size: int = 224) -> torch.Tensor:
    """256x256x3 uint8 (RGB) -> 1x3xSxS normalised float tensor (same as the test loader)."""
    x = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1)
    x = T.Resize((size, size), antialias=True)(x).float() / 255.0
    return T.Normalize(IMAGENET_MEAN, IMAGENET_STD)(x)[None]


def load_ensemble(cfg: dict, model_name: str, variant: str, seeds=None) -> list[torch.nn.Module]:
    seeds = seeds or cfg["phase5"]["seeds"]
    nets = []
    for s in seeds:
        ck = cfg["paths"]["outputs"] / "checkpoints" / f"{model_name}_{variant}_s{s}.pt"
        if not ck.exists():
            raise FileNotFoundError(f"{ck} missing - run scripts/phase5_train.py first")
        m = build_model(model_name, len(cfg["class_names"]), pretrained=False)
        m.load_state_dict(torch.load(ck, weights_only=True))
        nets.append(m.eval())
    return nets


@torch.no_grad()
def predict_proba(nets: list[torch.nn.Module], x: torch.Tensor) -> np.ndarray:
    """Mean softmax over the ensemble. x: Nx3xHxW. Returns N x n_classes."""
    return np.mean([torch.softmax(m(x), 1).numpy() for m in nets], axis=0)


def variant_input(raw: np.ndarray, cfg: dict, variant: str) -> np.ndarray:
    return make_input(raw, cfg["phase5"]["variants"][variant], cfg)
