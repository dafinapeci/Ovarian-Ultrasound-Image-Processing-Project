"""PHASE 2b - Preprocessing study on REAL ultrasound images (training split only).

Sample: 20 group-representative TRAINING images per class (seeded). Validation and test
images are never used for choosing preprocessing parameters.

There is no clean reference for real images, so the metrics are no-reference ones
(src/ovarian/preprocessing/metrics.py):
  SSI  speckle suppression index   (lower = smoother)
  MPI  mean preservation index     (~1 = brightness kept)
  depth non-uniformity             (lower = brightness independent of depth)
  CNR  dark structure vs. surrounding tissue, on FIXED regions found once per image
       (Otsu on a Lee-filtered copy) so every variant is scored on the same pixels.

Experiments
  R1  speckle filters (best settings from the phantom study) on standardised images
  R2  point operations (none / stretch / global HE / CLAHE clip x tiles), each followed by
      the Lee filter (order CLAHE -> filter, chosen on phantoms)
  R3  own CLAHE implementation vs. OpenCV on all sampled images
Outputs: outputs/phase2/real/
    .venv\\Scripts\\python scripts\\phase2_real_study.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.preprocessing import metrics as M  # noqa: E402
from ovarian.preprocessing import point_ops as P  # noqa: E402
from ovarian.preprocessing import speckle_filters as F  # noqa: E402
from ovarian.preprocessing.standardize import standardize  # noqa: E402
from ovarian.utils import imread_any, set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

PER_CLASS = 20
LEE = {"win": 7}          # pipeline filter (texture-preserving, CNN input)
LEE_SEG = {"win": 15}     # stronger smoothing, only to locate the fixed CNR regions
FILTER_SET = {                                    # best setting of each filter on phantoms (E1)
    "gaussian": {"sigma": 0.8}, "median": {"k": 7},
    "bilateral": {"d": 11, "sigma_color": 80, "sigma_space": 5.5},
    "lee": LEE, "frost": {"win": 9, "damping": 0.5}, "nlm": {"h": 20},
}


def fixed_regions(g: np.ndarray, sector: np.ndarray):
    """Dark structures (cysts/follicles) and a tissue ring around them, found ONCE per image
    (Otsu on a Lee-filtered copy). Returns (inner, ring) or None if nothing usable."""
    sm = F.lee(g, **LEE_SEG)
    vals = sm[sector > 0]
    if vals.size < 500:
        return None
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((sm <= t) & (sector > 0)).astype(np.uint8)
    inner_sector = cv2.erode(sector, np.ones((15, 15), np.uint8))   # ignore the fan border
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    keep = np.zeros_like(dark)
    for i in range(1, n):
        comp = lab == i
        if stats[i, cv2.CC_STAT_AREA] >= 60 and (inner_sector[comp] > 0).all():
            keep[comp] = 1
    if keep.sum() < 60:
        return None
    inner = cv2.erode(keep, np.ones((5, 5), np.uint8))
    ring = (cv2.dilate(keep, np.ones((19, 19), np.uint8)) & ~cv2.dilate(keep, np.ones((7, 7), np.uint8))
            & (sector > 0) & (1 - dark))
    if inner.sum() < 20 or ring.sum() < 50:
        return None
    return inner, ring


def point_variants():
    v = {"none": lambda g, s: g, "stretch": lambda g, s: P.contrast_stretch(g, s),
         "global HE": lambda g, s: P.global_he(g)}
    for tiles in (4, 8):
        for clip in (1.0, 2.0, 3.0, 4.0, 6.0):
            v[f"CLAHE {clip:g}/{tiles}x{tiles}"] = (lambda c, t: lambda g, s: P.clahe_cv(g, c, t))(clip, tiles)
    return v


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase2" / "real"
    out.mkdir(parents=True, exist_ok=True)
    names = cfg["class_names"]

    train = pd.read_csv(cfg["paths"]["splits"] / "train.csv")
    sample = pd.concat([d.sample(min(PER_CLASS, len(d)), random_state=cfg["seed"])
                        for _, d in train[train["group_rep"]].groupby("label")])
    sample.to_csv(out / "sample.csv", index=False)
    imgs = []
    for _, r in sample.iterrows():
        raw = imread_any(image_path(cfg, r["rel_path"]))
        st = standardize(raw)
        imgs.append((r, raw, st))
    print(f"Sample: {len(imgs)} training images ({sample.groupby('class_name').size().to_dict()})")

    # ------------------------------------------------------------------ R1 filters
    rows = []
    for r, raw, st in imgs:
        g, sec = st["gray"], st["sector"]
        for name, prm in FILTER_SET.items():
            t0 = time.perf_counter()
            f = getattr(F, name)(g, **prm)
            ms = (time.perf_counter() - t0) * 1000
            rows.append({"class": r["class_name"], "filter": name, "ssi": M.ssi(g, f, sec),
                         "mpi": M.mpi(g, f, sec), "ms": ms})
    r1 = pd.DataFrame(rows)
    r1s = r1.groupby("filter")[["ssi", "mpi", "ms"]].agg(["mean", "std"]).round(3)
    r1s.to_csv(out / "r1_filters.csv")
    print("\nR1 - filters on real standardised images:\n", r1s.to_string())

    # ------------------------------------------------------------------ R2 point operations
    rows = []
    variants = point_variants()
    for r, raw, st in imgs:
        g, sec = st["gray"], st["sector"]
        reg = fixed_regions(g, sec)
        for vname, fn in variants.items():
            e = fn(g, sec)
            final = F.lee(e, **LEE)
            row = {"class": r["class_name"], "source": r["source"], "variant": vname,
                   "depth_nu": M.depth_nonuniformity(final, sec), "ssi": M.ssi(g, final, sec),
                   "mean": float(final[sec > 0].mean()), "entropy": M.entropy(final, sec)}
            row["cnr"] = M.cnr(final, *reg) if reg is not None else np.nan
            rows.append(row)
    r2 = pd.DataFrame(rows)
    r2.to_csv(out / "r2_point_ops_raw.csv", index=False)
    r2s = r2.groupby("variant", sort=False)[["depth_nu", "cnr", "ssi", "mean", "entropy"]].mean().round(4)
    r2s.to_csv(out / "r2_point_ops.csv")
    print(f"\nR2 - point operation + Lee(7); CNR on {r2['cnr'].notna().sum() // len(variants)} images with "
          f"usable dark regions:\n", r2s.to_string())
    by_class = (r2[r2["variant"].isin(["none", "CLAHE 2/8x8", "CLAHE 3/8x8", "CLAHE 4/8x8"])]
                .pivot_table(index="class", columns="variant", values=["cnr", "depth_nu"]).round(3))
    by_class.to_csv(out / "r2_by_class.csv")
    print("\nR2 by class:\n", by_class.to_string())

    # ------------------------------------------------------------------ R3 own CLAHE vs OpenCV
    diffs = [int(np.abs(P.clahe_cv(st["gray"], c, t).astype(int) - P.clahe_numpy(st["gray"], c, t).astype(int)).max())
             for _, _, st in imgs for c, t in [(2.0, 8), (3.0, 8), (4.0, 4)]]
    (out / "r3_clahe_check.json").write_text(json.dumps(
        {"images": len(imgs), "configs": 3, "max_abs_difference": max(diffs)}, indent=2))
    print(f"\nR3 - own CLAHE vs OpenCV: max |difference| = {max(diffs)} grey levels over {len(diffs)} runs")

    # ------------------------------------------------------------------ R4 anechoic fidelity
    # Global HE scores a higher CNR than CLAHE in R2. CNR rewards stretching ALL grey levels
    # apart; it does not ask whether a cyst still looks anechoic (black) RELATIVE to its
    # surroundings - the property that separates simple from complex cysts. R4 measures it.
    rows = []
    for r, raw, st in imgs:
        g, sec = st["gray"], st["sector"]
        reg = fixed_regions(g, sec)
        if reg is None:
            continue
        inner, ring = reg
        for op, im in [("none", g), ("CLAHE 2/8x8", P.clahe_cv(g, 2.0, 8)), ("global HE", P.global_he(g))]:
            x = F.lee(im, **LEE)
            rows.append({"class": r["class_name"], "op": op, "interior_mean": float(x[inner > 0].mean()),
                         "interior_to_ring": float(x[inner > 0].mean() / max(x[ring > 0].mean(), 1)),
                         "interior_cv": M.cv_region(x, inner)})
    r4 = pd.DataFrame(rows)
    r4s = r4.groupby("op", sort=False)[["interior_mean", "interior_to_ring", "interior_cv"]].mean().round(3)
    r4c = (r4[r4["class"].isin(["Simple Cyst", "Complex Cyst"])]
           .groupby(["class", "op"], sort=False)[["interior_mean", "interior_to_ring"]].mean().round(3))
    r4s.to_csv(out / "r4_anechoic_fidelity.csv")
    r4c.to_csv(out / "r4_anechoic_fidelity_cysts.csv")
    print(f"\nR4 - dark-structure fidelity after Lee 7x7 ({len(r4) // 3} images):\n", r4s.to_string(),
          "\n", r4c.to_string())

    # ------------------------------------------------------------------ figures
    # F1 pipeline stages, one example per class
    stages = ["Original", "Standardised (grey, letterbox)", "CLAHE 2 / 8x8", "CLAHE + Lee 7x7 (final)"]
    fig, axes = plt.subplots(len(names), 4, figsize=(9.2, 2.25 * len(names)))
    for lab_ in range(len(names)):
        r, raw, st = next(x for x in imgs if x[0]["label"] == lab_)
        e = P.clahe_cv(st["gray"], 2.0, 8)
        panels = [raw[:, :, ::-1] if raw.ndim == 3 else raw, st["gray"], e, F.lee(e, **LEE)]
        for k, im in enumerate(panels):
            ax = axes[lab_, k]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if lab_ == 0:
                ax.set_title(stages[k], fontsize=8.5)
            if k == 0:
                ax.set_ylabel(names[lab_], fontsize=9)
    fig.suptitle("Preprocessing stages on training images (one per class)", fontweight="bold")
    fig.tight_layout()
    viz.save(fig, out / "fig_real_pipeline.png")

    # F2 filter comparison with zoom (a PCOS image: many small follicles = hardest case)
    r, raw, st = next(x for x in imgs if x[0]["class_name"] == "PCOS")
    e = P.clahe_cv(st["gray"], 2.0, 8)
    ys, xs = np.nonzero(st["sector"])
    cy, cx = int(ys.mean()), int(xs.mean())
    y0, x0 = np.clip(cy - 45, 0, 166), np.clip(cx - 45, 0, 166)
    panels = [("CLAHE only", e)] + [(n, getattr(F, n)(e, **p)) for n, p in FILTER_SET.items()]
    fig, axes = plt.subplots(2, len(panels), figsize=(2.0 * len(panels), 4.3))
    for k, (t, im) in enumerate(panels):
        axes[0, k].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, k].add_patch(plt.Rectangle((x0, y0), 90, 90, fill=False, ec=viz.CLASS_COLORS[1], lw=1))
        axes[0, k].set_title(t, fontsize=8)
        axes[1, k].imshow(im[y0:y0 + 90, x0:x0 + 90], cmap="gray", vmin=0, vmax=255)
        for rr in range(2):
            axes[rr, k].axis("off")
    fig.suptitle(f"Speckle filters after CLAHE on a real PCOS image ({Path(r['rel_path']).name}); bottom: zoom",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_real_filters.png")

    # F3 intensity profile across a dark follicle (Dominant Follicle image)
    best_img, best_area = None, 0
    for r, raw, st in imgs:
        if r["class_name"] != "Dominant Follicle":
            continue
        reg = fixed_regions(st["gray"], st["sector"])
        if reg is not None and reg[0].sum() > best_area:
            best_img, best_area = (r, st, reg), reg[0].sum()
    r, st, (inner, ring) = best_img
    e = P.clahe_cv(st["gray"], 2.0, 8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(inner)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cy, cx = int(cents[k][1]), int(cents[k][0])
    w = stats[k, cv2.CC_STAT_WIDTH]
    xa, xb = max(0, cx - w), min(255, cx + w)
    prof = {"CLAHE only": e, "Gaussian sigma 2.5": F.gaussian(e, 2.5), "Median 7x7": F.median(e, 7),
            "Lee 7x7": F.lee(e, **LEE), "Lee 15x15": F.lee(e, **LEE_SEG)}
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 2.2]})
    ax0.imshow(e, cmap="gray"); ax0.axhline(cy, color=viz.CLASS_COLORS[1], lw=1)
    ax0.axvline(xa, color=viz.CLASS_COLORS[1], lw=0.6, ls=":"); ax0.axvline(xb, color=viz.CLASS_COLORS[1], lw=0.6, ls=":")
    ax0.axis("off"); ax0.set_title(Path(r["rel_path"]).name, fontsize=8)
    colors = [viz.TEXT_2, viz.CLASS_COLORS[1], viz.CLASS_COLORS[3], viz.CLASS_COLORS[0], viz.CLASS_COLORS[2]]
    for (lbl, im), c in zip(prof.items(), colors):
        lw = 1.0 if lbl == "CLAHE only" else 2.0
        ax1.plot(np.arange(xa, xb), im[cy, xa:xb], color=c, lw=lw, label=lbl,
                 alpha=0.7 if lbl == "CLAHE only" else 1)
    ax1.set_xlabel("x (pixels) along the marked row"); ax1.set_ylabel("Grey level")
    ax1.legend(fontsize=8, ncol=2, loc="upper center")
    ax1.set_title("Profile across a follicle: Gaussian smears the walls; median and Lee keep them steep")
    fig.tight_layout()
    viz.save(fig, out / "fig_real_profile.png")

    # F4 histograms: none vs global HE vs CLAHE
    r, raw, st = next(x for x in imgs if x[0]["class_name"] == "Simple Cyst")
    g, sec = st["gray"], st["sector"]
    vs = [("Standardised", g), ("Global HE", P.global_he(g)), ("CLAHE 2 / 8x8", P.clahe_cv(g, 2.0, 8))]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.4), gridspec_kw={"height_ratios": [1.4, 1]})
    for k, (t, im) in enumerate(vs):
        axes[0, k].imshow(im, cmap="gray", vmin=0, vmax=255); axes[0, k].axis("off")
        axes[0, k].set_title(t, fontsize=9)
        axes[1, k].hist(im[sec > 0], bins=64, range=(0, 255), color=viz.CLASS_COLORS[0], edgecolor="white", lw=0.3)
        axes[1, k].set_xlabel("Grey level (inside scan sector)")
    axes[1, 0].set_ylabel("Pixels")
    fig.suptitle("Global HE lifts speckle inside the anechoic cyst and saturates the wall; CLAHE keeps the cyst dark",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_real_histograms.png")

    # F5 CLAHE trade-off on real images
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for j, tiles in enumerate((4, 8)):
        sub = r2s.loc[[f"CLAHE {c:g}/{tiles}x{tiles}" for c in (1.0, 2.0, 3.0, 4.0, 6.0)]]
        x = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0]
        for ax, met in zip(axes, ["depth_nu", "cnr", "ssi"]):
            y = [r2s.loc["none", met]] + sub[met].tolist()
            ax.plot(x, y, marker="o", ms=4, lw=2, color=viz.CLASS_COLORS[j], label=f"{tiles}x{tiles} tiles")
    for ax, t in zip(axes, ["Depth non-uniformity (lower = flatter)", "CNR dark structure vs tissue",
                            "SSI vs. standardised (lower = smoother)"]):
        ax.set_title(t); ax.set_xlabel("CLAHE clip limit (0 = none)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Real training images: CLAHE (then Lee 7x7), mean of 100 images", fontweight="bold",
                 fontsize=10, y=1.03)
    fig.tight_layout()
    viz.save(fig, out / "fig_real_clahe_tradeoff.png")

    # F6 Lee window on real images: the phantom optimum (15) over-smooths real echotexture
    wins = [None, 5, 7, 9, 15]
    picks = [next(x for x in imgs if x[0]["class_name"] == c) for c in ("Normal", "PCOS", "Complex Cyst")]
    fig, axes = plt.subplots(len(picks), len(wins), figsize=(2.3 * len(wins), 2.4 * len(picks)))
    for rr, (r, raw, st) in enumerate(picks):
        e = P.clahe_cv(st["gray"], 2.0, 8)
        ys, xs = np.nonzero(st["sector"])
        cy, cx = int(ys.mean()), int(xs.mean())
        y0, x0 = np.clip(cy - 50, 0, 156), np.clip(cx - 50, 0, 156)
        for k, w in enumerate(wins):
            im = e if w is None else F.lee(e, win=w)
            axes[rr, k].imshow(im[y0:y0 + 100, x0:x0 + 100], cmap="gray", vmin=0, vmax=255)
            axes[rr, k].axis("off")
            if rr == 0:
                axes[rr, k].set_title("CLAHE only" if w is None else f"+ Lee {w}x{w}", fontsize=9)
    fig.suptitle("Lee window size on real images (100x100 crops after CLAHE 2/8x8)", fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_real_lee_window.png")


if __name__ == "__main__":
    main()
