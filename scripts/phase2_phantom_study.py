"""PHASE 2a - Speckle-filter and CLAHE study on synthetic phantoms (ground truth available).

Experiments
  E1  every filter x parameter setting, 20 phantoms x 2 speckle strengths (0.6, 1.0):
      PSNR, SSIM, EPI against the clean phantom + runtime per image
  E2  CLAHE clip limit x tile grid, applied after the best filter:
      CNR (cyst vs. surrounding stroma) = contrast gain, and CV in stroma = noise amplification
  E3  ORDER of operations: CLAHE only / filter -> CLAHE / CLAHE -> filter

Outputs in outputs/phase2/phantom/: CSV tables + figures.
    .venv\\Scripts\\python scripts\\phase2_phantom_study.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import load_config  # noqa: E402
from ovarian.preprocessing import metrics as M  # noqa: E402
from ovarian.preprocessing.phantom import add_speckle, make_phantom, to_u8  # noqa: E402
from ovarian.preprocessing.point_ops import clahe_cv, global_he  # noqa: E402
from ovarian.preprocessing.speckle_filters import FILTERS  # noqa: E402
from ovarian.utils import set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

N_PHANTOMS = 20
STRENGTHS = (0.6, 1.0)


def cnr_regions(labels: np.ndarray, ovary: np.ndarray):
    """Cyst interior (eroded 2 px, away from the boundary) and a stroma ring 3-9 px outside
    the cysts, restricted to the ovary. The ring compares each cyst with ITS neighbourhood."""
    cyst = (labels > 0).astype(np.uint8)
    inner = cv2.erode(cyst, np.ones((5, 5), np.uint8))
    ring = cv2.dilate(cyst, np.ones((19, 19), np.uint8)) & ~cv2.dilate(cyst, np.ones((7, 7), np.uint8))
    ring = ring & ovary.astype(np.uint8)
    stroma = ovary.astype(np.uint8) & (1 - cv2.dilate(cyst, np.ones((7, 7), np.uint8)))
    stroma = cv2.erode(stroma, np.ones((9, 9), np.uint8))          # stay away from the capsule
    return inner, ring, stroma


def cfg_name(name, params):
    return name + "(" + ",".join(f"{k}={v}" for k, v in params.items()) + ")"


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase2" / "phantom"
    out.mkdir(parents=True, exist_ok=True)

    phantoms = []
    for i in range(N_PHANTOMS):
        f, lab, ov = make_phantom(seed=cfg["seed"] + i)
        phantoms.append((to_u8(f), lab, ov, {s: to_u8(add_speckle(f, s, seed=cfg["seed"] + i)) for s in STRENGTHS}))

    # ------------------------------------------------------------------ E1 filters
    rows = []
    for name, (fn, grid) in FILTERS.items():
        for params in [None] + grid if name == "gaussian" else grid:
            if params is None:
                continue
            for i, (clean, lab, ov, noisy) in enumerate(phantoms):
                for s in STRENGTHS:
                    t0 = time.perf_counter()
                    den = fn(noisy[s], **params)
                    dt = (time.perf_counter() - t0) * 1000
                    rows.append({"filter": name, "config": cfg_name(name, params), "strength": s,
                                 "phantom": i, "psnr": M.psnr(clean, den), "ssim": M.ssim(clean, den),
                                 "epi": M.epi(clean, den), "ms": dt})
    for i, (clean, lab, ov, noisy) in enumerate(phantoms):        # reference row: no filtering
        for s in STRENGTHS:
            rows.append({"filter": "none", "config": "none", "strength": s, "phantom": i,
                         "psnr": M.psnr(clean, noisy[s]), "ssim": M.ssim(clean, noisy[s]),
                         "epi": M.epi(clean, noisy[s]), "ms": 0.0})
    e1 = pd.DataFrame(rows)
    e1.to_csv(out / "e1_filters_raw.csv", index=False)
    e1["q"] = e1["ssim"] * e1["epi"]
    summ = (e1.groupby(["filter", "config", "strength"])[["psnr", "ssim", "epi", "q", "ms"]]
            .agg(["mean", "std"]).round(4))
    summ.to_csv(out / "e1_filters_summary.csv")

    # Selection criterion Q = SSIM x EPI at full speckle (strength 1.0). SSIM alone rewards
    # any smoothing on a mostly flat phantom (a Gaussian blur scores well while destroying
    # edges); EPI alone rewards doing nothing. The product is high only if BOTH are high.
    full = e1[e1["strength"] == 1.0].groupby(["filter", "config"])[["psnr", "ssim", "epi", "q", "ms"]].mean()
    best = full.reset_index().sort_values("q", ascending=False).groupby("filter").head(1)
    best = best.set_index("filter").loc[["none", "gaussian", "median", "bilateral", "lee", "frost", "nlm"]]
    best.round(4).to_csv(out / "e1_best_per_filter.csv")
    print("E1 - best configuration per filter (strength 1.0, mean of 20 phantoms):\n",
          best.round(3).to_string())
    print("\nAll configurations (strength 1.0):\n", full.round(3).sort_values("q", ascending=False).to_string())

    # ------------------------------------------------------------------ E2 CLAHE sweep
    # the CLAHE study uses the overall best filter (highest Q) so the result transfers to the pipeline
    chosen = best.drop(index=["none"]).sort_values("q", ascending=False).index[0]
    fn, grid = FILTERS[chosen]
    chosen_params = next(p for p in grid if cfg_name(chosen, p) == best.loc[chosen, "config"])
    print(f"\nE2/E3 use filter: {best.loc[chosen, 'config']}")

    def measure(img, lab, ov, inner, ring, stroma):
        return {"cnr": M.cnr(img, inner, ring), "stroma_cv": M.cv_region(img, stroma),
                "depth_nu": M.depth_nonuniformity(img, stroma),
                "otsu_dice": M.otsu_dice(img, lab > 0, ov), "entropy": M.entropy(img)}

    # ------------------------------------------------------------------ E2 order of operations
    # default CLAHE (clip 2, 8x8) - the usual literature setting - only to compare ORDERS.
    # Run for the phantom-optimal window AND for the 7x7 window used on real images
    # (real tissue texture is over-smoothed by large windows, see docs/phase2_preprocessing.md).
    windows = sorted({chosen_params["win"], 7}) if chosen == "lee" else [None]
    rows = []
    for win in windows:
        prm = dict(chosen_params, **({"win": win} if win else {}))
        for i, (clean, lab, ov, noisy) in enumerate(phantoms):
            regions = cnr_regions(lab, ov)
            g = noisy[1.0]
            variants = {
                "raw": g,
                "CLAHE only": clahe_cv(g, 2.0, 8),
                "filter only": fn(g, **prm),
                "filter -> CLAHE": clahe_cv(fn(g, **prm), 2.0, 8),
                "CLAHE -> filter": fn(clahe_cv(g, 2.0, 8), **prm),
                "global HE -> filter": fn(global_he(g), **prm),
            }
            for k, img in variants.items():
                rows.append({"window": win, "order": k, "phantom": i, **measure(img, lab, ov, *regions)})
    e2 = pd.DataFrame(rows)
    e2s = (e2.groupby(["window", "order"], sort=False)[["cnr", "stroma_cv", "depth_nu", "otsu_dice"]]
           .agg(["mean", "std"]).round(4))
    e2s.to_csv(out / "e2_order.csv")
    print("\nE2 - order of operations (CLAHE clip 2, 8x8 tiles):\n", e2s.to_string())
    clahe_first = all(e2s.loc[(w, "CLAHE -> filter"), ("otsu_dice", "mean")]
                      > e2s.loc[(w, "filter -> CLAHE"), ("otsu_dice", "mean")] for w in windows)
    order_name = "CLAHE -> filter" if clahe_first else "filter -> CLAHE"
    print(f"Order used for the CLAHE sweep: {order_name}")

    # ------------------------------------------------------------------ E3 CLAHE x filter-window sweep
    # in the winning order; the Lee window is re-tuned jointly because CLAHE changes the noise level
    win_grid = (5, 7, 11, 15, 21) if chosen == "lee" else (None,)
    rows = []
    for i, (clean, lab, ov, noisy) in enumerate(phantoms):
        regions = cnr_regions(lab, ov)
        g = noisy[1.0]
        for win in win_grid:
            p = dict(chosen_params, **({"win": win} if win else {}))
            for tiles in (4, 8, 16):
                for clip in (0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
                    if clip == 0:
                        img = fn(g, **p)
                    elif clahe_first:
                        img = fn(clahe_cv(g, clip, tiles), **p)
                    else:
                        img = clahe_cv(fn(g, **p), clip, tiles)
                    rows.append({"win": win, "tiles": tiles, "clip": clip, "phantom": i,
                                 **measure(img, lab, ov, *regions)})
    e3 = pd.DataFrame(rows)
    e3s = (e3.groupby(["win", "tiles", "clip"])[["cnr", "stroma_cv", "depth_nu", "otsu_dice", "entropy"]]
           .mean().round(4))
    e3s.to_csv(out / "e3_clahe_sweep.csv")
    top = e3s.sort_values("otsu_dice", ascending=False).head(10)
    print(f"\nE3 - CLAHE x window sweep ({order_name}), top 10 by Otsu Dice:\n", top.to_string())
    best_win = top.index[0][0]
    e2s_plot = e3s.loc[best_win]                       # curves for the figure (best window)

    # ------------------------------------------------------------------ figures
    # F1: visual comparison on phantom 0, with a zoom on the septated cyst
    clean, lab, ov, noisy = phantoms[0]
    g = noisy[1.0]
    def short(name, params):                      # two-line panel title, e.g. "lee\nwin=17"
        return name + "\n" + ", ".join(f"{k}={v}" for k, v in params.items() if k != "sigma_space")

    panels = [("Clean phantom\n ", clean), ("Speckled\ns = 1.0", g)]
    for fname in ["gaussian", "median", "bilateral", "lee", "frost", "nlm"]:
        fn_, grid_ = FILTERS[fname]
        p = next(p for p in grid_ if cfg_name(fname, p) == best.loc[fname, "config"])
        panels.append((short(fname, p), fn_(g, **p)))
        if fname == "lee" and p.get("win") != 7:   # also show the window used on real images
            panels.append(("lee (pipeline)\nwin=7", fn_(g, win=7)))
    big = np.bincount(lab.ravel())[1:].argmax() + 1
    cy, cx = np.argwhere(lab == big).mean(axis=0).astype(int)
    y0, x0 = np.clip(cy - 40, 0, 176), np.clip(cx - 40, 0, 176)
    fig, axes = plt.subplots(2, len(panels), figsize=(1.9 * len(panels), 4.6))
    for k, (title, img) in enumerate(panels):
        axes[0, k].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, k].add_patch(plt.Rectangle((x0, y0), 80, 80, fill=False, ec=viz.CLASS_COLORS[1], lw=1))
        ssim_txt = f"\nSSIM {M.ssim(clean, img):.3f}" if k >= 1 else "\n "
        axes[0, k].set_title(title + ssim_txt, fontsize=7.5, fontweight="normal")
        axes[1, k].imshow(img[y0:y0 + 80, x0:x0 + 80], cmap="gray", vmin=0, vmax=255)
        for r in range(2):
            axes[r, k].axis("off")
    fig.suptitle("Speckle filters on a synthetic ovary phantom (best setting of each filter); bottom row: 80x80 zoom",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_phantom_filters.png")

    # F2: PSNR / SSIM / EPI of the best setting per filter, both speckle strengths
    order = ["none", "gaussian", "median", "bilateral", "lee", "frost", "nlm"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, met, lab_ in zip(axes, ["psnr", "ssim", "epi"], ["PSNR (dB)", "SSIM", "EPI"]):
        for j, s in enumerate(STRENGTHS):
            vals, errs = [], []
            for fl in order:
                cfgn = best.loc[fl, "config"]
                sel = e1[(e1["config"] == cfgn) & (e1["strength"] == s)][met]
                vals.append(sel.mean()); errs.append(sel.std())
            ax.bar(np.arange(len(order)) + (j - 0.5) * 0.38, vals, 0.36, yerr=errs, capsize=2,
                   color=viz.CLASS_COLORS[j], label=f"speckle s = {s}", edgecolor="white",
                   error_kw={"elinewidth": 0.8, "ecolor": viz.TEXT_2})
        ax.set_xticks(range(len(order)), order, rotation=35, fontsize=8)
        ax.set_title(lab_)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Filter quality vs. clean phantom (mean +- std over 20 phantoms; best setting per filter)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_phantom_filter_metrics.png")

    # F3: CLAHE trade-off
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    for j, tiles in enumerate((4, 8, 16)):
        d = e2s_plot.loc[tiles]
        for ax, met in zip(axes, ["cnr", "stroma_cv", "depth_nu", "otsu_dice"]):
            ax.plot(d.index, d[met], marker="o", ms=4, lw=2, color=viz.CLASS_COLORS[j], label=f"{tiles}x{tiles} tiles")
            ax.annotate(f"{tiles}x{tiles}", (d.index[-1], d[met].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=viz.TEXT_2, va="center")
    axes[0].set_title("Cyst-to-stroma CNR (higher = more visible)")
    axes[1].set_title("CV in stroma (higher = more noise)")
    axes[2].set_title("Depth non-uniformity (lower = flatter)")
    axes[3].set_title("Otsu cyst Dice (higher = better)")
    for ax in axes:
        ax.set_xlabel("CLAHE clip limit (0 = no CLAHE)")
    fig.suptitle(f"CLAHE sweep on phantoms, order {order_name}, filter window {best_win} "
                 "(mean of 20 phantoms)", fontweight="bold", fontsize=10, y=1.03)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    viz.save(fig, out / "fig_phantom_clahe_tradeoff.png")


if __name__ == "__main__":
    main()
