"""Evaluation tools for Phase 5.

METRICS (test set = one representative image per scan group, so every scan counts once)
  accuracy, balanced accuracy (mean per-class recall: robust to the small Normal class),
  macro-F1 (unweighted mean of per-class F1: every class counts equally),
  weighted-F1 (per-class F1 weighted by class size), per-class precision / recall.
PAIRED COMPARISON of two models on the SAME test images
  McNemar exact test: only discordant images matter, b = A right & B wrong, c = A wrong &
  B right; under H0 (equal error rates) b ~ Binomial(b + c, 0.5).
  Paired bootstrap: resample the test images with replacement (2,000 times), recompute
  macro-F1 of both models on the same resample, report the 2.5 / 97.5 % quantiles of the
  difference. A CI that contains 0 means "no evidence of a difference".
GRAD-CAM (Selvaraju et al., 2017)
  For class c and the last convolutional feature maps A_k: weights a_k = mean over pixels of
  d(score_c)/d(A_k); map = ReLU(sum_k a_k A_k), upsampled to the image. Shows WHICH pixels
  pushed the decision. Here also measured: the share of the map's mass that lies on the
  letterbox padding or outside the scan sector (= attention to non-anatomical pixels).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from torch import nn


def metrics(y: np.ndarray, p: np.ndarray, labels=None) -> dict:
    labels = labels if labels is not None else np.unique(np.concatenate([y, p]))
    return {"accuracy": float((y == p).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, p, labels=labels, average="weighted", zero_division=0))}


def per_class(y: np.ndarray, p: np.ndarray, n_cls: int) -> dict:
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(n_cls), zero_division=0)
    return {"precision": pr, "recall": rc, "f1": f1, "support": sup}


def mcnemar(y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    a_ok, b_ok = pa == y, pb == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"A_right_B_wrong": b, "A_wrong_B_right": c, "p_mcnemar": float(p)}


def bootstrap_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_cls: int, n: int = 2000,
                   seed: int = 0) -> dict:
    """Macro-F1(B) - macro-F1(A) with a paired percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    labels = list(range(n_cls))
    base = f1_score(y, pb, labels=labels, average="macro", zero_division=0) - \
        f1_score(y, pa, labels=labels, average="macro", zero_division=0)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = (f1_score(y[idx], pb[idx], labels=labels, average="macro", zero_division=0) -
                    f1_score(y[idx], pa[idx], labels=labels, average="macro", zero_division=0))
    return {"delta_macro_f1": float(base), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975)), "p_boot_le0": float((diffs <= 0).mean())}


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model, self.acts, self.grads = model.eval(), None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, _m, _inp, out):
        self.acts = out
        out.register_hook(self._bwd)

    def _bwd(self, g):
        self.grads = g

    def __call__(self, x: torch.Tensor, cls: int | None = None) -> tuple[np.ndarray, int]:
        """x: 1x3xHxW normalised tensor. Returns (map in [0,1] at HxW, class used)."""
        self.model.zero_grad()
        logits = self.model(x)
        cls = int(logits.argmax(1)) if cls is None else cls
        logits[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        return cam / (cam.max() + 1e-12), cls
