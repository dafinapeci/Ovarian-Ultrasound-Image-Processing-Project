"""PHASE 4a - Are the geometric features measured correctly?

V1  Ideal digital disks (radius 2-40 px) and ellipses (known eccentricity): circularity with
    three perimeter estimators. The true circularity of a disk is exactly 1; deviations are
    pure DISCRETISATION bias of the estimator, which matters for small follicles.
V2  Test phantoms (same seeds as the Phase 3 test set): run the full pipeline
    (CLAHE -> Lee 15 -> segmentation), match each predicted object to its true object
    (IoU >= 0.5), and compare features measured on the prediction with the same features
    measured on the ground-truth object.
Outputs: outputs/phase4/validation/
    .venv\\Scripts\\python scripts\\phase4_phantom_validation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage.measure import regionprops  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import load_config  # noqa: E402
from ovarian.features.geometry import circularity, object_features  # noqa: E402
from ovarian.preprocessing.phantom import add_speckle, make_pcos_phantom, make_phantom, to_u8  # noqa: E402
from ovarian.preprocessing.point_ops import clahe_cv  # noqa: E402
from ovarian.preprocessing.speckle_filters import lee  # noqa: E402
from ovarian.segmentation.pipeline import phantom_roi, segment  # noqa: E402
from ovarian.utils import set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

N = 20


def disk_mask(r: float, size: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    c = size / 2 + 0.3                      # off-grid centre, as in real images
    return ((yy - c) ** 2 + (xx - c) ** 2 <= r * r).astype(np.uint8)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase4" / "validation"
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- V1 ideal shapes
    rows = []
    for r in [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]:
        m = disk_mask(r)
        rp = regionprops(m)[0]
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        rows.append({"radius": r, "area": rp.area,
                     "circ_perimeter": circularity(rp.area, rp.perimeter),
                     "circ_crofton": circularity(rp.area, rp.perimeter_crofton),
                     "circ_contour": circularity(rp.area, cv2.arcLength(cnts[0], True))})
    v1 = pd.DataFrame(rows)
    v1.round(4).to_csv(out / "v1_disk_circularity.csv", index=False)
    print("V1 - circularity of ideal digital disks (true value 1):\n", v1.round(3).to_string(index=False))

    rows = []
    for a, b in [(30, 30), (30, 24), (30, 18), (30, 12), (30, 6)]:
        m = np.zeros((128, 128), np.uint8)
        cv2.ellipse(m, (64, 64), (a, b), 0, 0, 360, 1, -1)
        rp = regionprops(m)[0]
        rows.append({"a": a, "b": b, "true_ecc": np.sqrt(1 - (b / a) ** 2), "measured_ecc": rp.eccentricity})
    v1e = pd.DataFrame(rows)
    v1e.round(4).to_csv(out / "v1_ellipse_eccentricity.csv", index=False)
    print("\nV1 - eccentricity of ideal ellipses:\n", v1e.round(3).to_string(index=False))

    # ------------------------------------------------------------- V2 test phantoms
    seg_p = cfg["segmentation"]
    rows = []
    for layout, mk in (("standard", make_phantom), ("pcos", make_pcos_phantom)):
        for i in range(N):
            s = cfg["seed"] + 1000 + i                                # Phase 3 TEST phantoms
            f, gt, ov = mk(seed=s)
            g = to_u8(add_speckle(f, 1.0, seed=s))
            roi = phantom_roi(ov)
            pred = segment(lee(clahe_cv(g, 2.0, 8), win=15), roi, seg_p)["labels"]
            fp = {o["label"]: o for o in object_features(pred, g, roi)}
            fg = {o["label"]: o for o in object_features(gt, g, roi)}
            for a in fp:
                pa = pred == a
                cand = np.unique(gt[pa])
                for b in cand[cand > 0]:
                    gb = gt == b
                    iou = (pa & gb).sum() / (pa | gb).sum()
                    if iou >= 0.5:
                        row = {"layout": layout, "phantom": i, "iou": iou}
                        for k in ("area", "eq_diameter", "circularity", "eccentricity", "aspect", "solidity", "echo_ratio"):
                            row[f"{k}_true"], row[f"{k}_pred"] = fg[b][k], fp[a][k]
                        rows.append(row)
    v2 = pd.DataFrame(rows)
    v2.to_csv(out / "v2_matched_objects.csv", index=False)
    summ = []
    # Relative errors only for unbounded size features; bounded shape features in [0, 1] get
    # ABSOLUTE errors (a relative error of eccentricity near 0, i.e. near-circles, is meaningless)
    for k in ("area", "eq_diameter", "circularity", "eccentricity", "aspect", "solidity", "echo_ratio"):
        t, p = v2[f"{k}_true"], v2[f"{k}_pred"]
        rel = (p - t) / t.replace(0, np.nan)
        relative = k in ("area", "eq_diameter")
        summ.append({"feature": k, "n": len(v2), "mean_true": t.mean(), "mean_pred": p.mean(),
                     "bias": 100 * rel.mean() if relative else (p - t).mean(),
                     "abs_error": 100 * rel.abs().mean() if relative else (p - t).abs().mean(),
                     "unit": "%" if relative else "absolute",
                     "pearson_r": np.corrcoef(t, p)[0, 1], "true_std": t.std()})
    v2s = pd.DataFrame(summ).round(3)
    v2s.to_csv(out / "v2_feature_accuracy.csv", index=False)
    print(f"\nV2 - features on segmented vs. true objects ({len(v2)} matched objects, test phantoms):\n",
          v2s.to_string(index=False))

    # ------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for j, (col, lab) in enumerate([("circ_perimeter", "chain code (skimage 'perimeter')"),
                                    ("circ_crofton", "Crofton formula"),
                                    ("circ_contour", "polygon contour (OpenCV arcLength)")]):
        ax.plot(v1["radius"], v1[col], marker="o", ms=4, lw=2, color=viz.CLASS_COLORS[j], label=lab)
    ax.axhline(1.0, color=viz.TEXT_2, lw=1, ls="--")
    ax.set_xlabel("disk radius (pixels)"); ax.set_ylabel("measured circularity 4πA/P²")
    ax.set_title("Circularity of ideal digital disks (true value = 1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    viz.save(fig, out / "fig_disk_circularity.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, k, t in zip(axes, ("eq_diameter", "circularity", "echo_ratio"),
                        ("Equivalent diameter (px)", "Circularity", "Echo ratio (inside / ring)")):
        for j, layout in enumerate(("standard", "pcos")):
            d = v2[v2["layout"] == layout]
            ax.scatter(d[f"{k}_true"], d[f"{k}_pred"], s=10, alpha=0.6, color=viz.CLASS_COLORS[j],
                       label=f"{layout} phantoms", edgecolors="none")
        lo = min(v2[f"{k}_true"].min(), v2[f"{k}_pred"].min())
        hi = max(v2[f"{k}_true"].max(), v2[f"{k}_pred"].max())
        ax.plot([lo, hi], [lo, hi], color=viz.TEXT_2, lw=1, ls="--")
        ax.set_xlabel("measured on true object"); ax.set_ylabel("measured on segmented object")
        ax.set_title(t)
    axes[0].legend(fontsize=8)
    fig.suptitle("Feature accuracy on test phantoms (dashed: perfect agreement)", fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_feature_accuracy.png")


if __name__ == "__main__":
    main()
