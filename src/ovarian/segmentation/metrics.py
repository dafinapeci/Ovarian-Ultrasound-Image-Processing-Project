"""Segmentation metrics (all need ground truth -> phantom only).

PIXEL LEVEL
  dice  2|P n G| / (|P| + |G|)        iou  |P n G| / |P u G|      (IoU = Dice / (2 - Dice))
OBJECT LEVEL (instances; what watershed is about)
  match predicted and true objects one-to-one when IoU >= 0.5 (IoU > 0.5 guarantees that a
  true object can match at most one prediction, so greedy matching is exact)
  TP = matched pairs, FP = unmatched predictions, FN = unmatched true objects
  object precision TP/(TP+FP), recall TP/(TP+FN), F1 = harmonic mean
  count error |#pred - #true|
  merges = predictions covering >= 2 true objects (>= 50 % of each) -> UNDER-segmentation
  splits = true objects covered by >= 2 predictions (>= 25 % each)  -> OVER-segmentation
BOUNDARY LEVEL (edge detection)
  boundary F1 with tolerance d: a predicted edge pixel is correct if a true edge lies within
  d pixels (and vice versa for recall). Distances via the distance transform.
"""
from __future__ import annotations

import cv2
import numpy as np


def dice(p: np.ndarray, g: np.ndarray) -> float:
    p, g = p > 0, g > 0
    s = p.sum() + g.sum()
    return float(2 * (p & g).sum() / s) if s else 1.0


def iou(p: np.ndarray, g: np.ndarray) -> float:
    p, g = p > 0, g > 0
    u = (p | g).sum()
    return float((p & g).sum() / u) if u else 1.0


def object_metrics(pred_lab: np.ndarray, gt_lab: np.ndarray, thr: float = 0.5) -> dict:
    pid = [i for i in np.unique(pred_lab) if i > 0]
    gid = [i for i in np.unique(gt_lab) if i > 0]
    # overlap counts via a joint histogram (fast for a few hundred objects)
    inter = {}
    both = (pred_lab > 0) & (gt_lab > 0)
    for a, b in zip(pred_lab[both], gt_lab[both]):
        inter[(a, b)] = inter.get((a, b), 0) + 1
    parea = {i: int((pred_lab == i).sum()) for i in pid}
    garea = {j: int((gt_lab == j).sum()) for j in gid}
    tp_pairs = [(a, b) for (a, b), n in inter.items() if n / (parea[a] + garea[b] - n) >= thr]
    tp = len(tp_pairs)
    fp, fn = len(pid) - tp, len(gid) - tp
    prec = tp / (tp + fp) if pid else 1.0
    rec = tp / (tp + fn) if gid else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    merges = sum(1 for a in pid if sum(1 for (x, b), n in inter.items() if x == a and n >= 0.5 * garea[b]) >= 2)
    splits = sum(1 for b in gid if sum(1 for (a, y), n in inter.items() if y == b and n >= 0.25 * garea[b]) >= 2)
    return {"obj_precision": prec, "obj_recall": rec, "obj_f1": f1, "n_pred": len(pid), "n_true": len(gid),
            "count_err": abs(len(pid) - len(gid)), "merges": merges, "splits": splits}


def boundary_f1(pred_edges: np.ndarray, true_edges: np.ndarray, tol: int = 2) -> dict:
    p, g = pred_edges > 0, true_edges > 0
    if not p.any() or not g.any():
        return {"b_precision": 0.0, "b_recall": 0.0, "b_f1": 0.0}
    dg = cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 3)
    prec = float((dg[p] <= tol).mean())
    rec = float((dp[g] <= tol).mean())
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"b_precision": prec, "b_recall": rec, "b_f1": f1}


def label_boundaries(lab: np.ndarray) -> np.ndarray:
    """1-px boundaries of every labelled region (including between touching instances)."""
    k = np.ones((3, 3), np.uint8)
    lab32 = lab.astype(np.float32)
    return ((cv2.dilate(lab32, k) != cv2.erode(lab32, k)) * 255).astype(np.uint8)
