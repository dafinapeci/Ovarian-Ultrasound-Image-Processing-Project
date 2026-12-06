"""PHASE 6b - Block diagram of the whole processing pipeline (report Figure 1, slides), and a
slide-sized crop of the Grad-CAM figure (the four cyst rows) -> outputs/phase6/fig_gradcam_cysts.png

    .venv\\Scripts\\python scripts\\phase6_diagram.py   -> outputs/phase6/fig_pipeline.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import load_config  # noqa: E402
from ovarian.viz import plt  # noqa: E402

BLUE, ORANGE, GREEN, YELLOW, PINK = viz.CLASS_COLORS
GREY = "#8a8985"


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=color + "22", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=8.6, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.062, body, ha="center", va="top", fontsize=7.2, linespacing=1.35)


def arrow(ax, a, b, color=GREY, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.2, ls=ls))


def main() -> None:
    cfg = load_config()
    viz.apply_style()
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    w, h = 0.17, 0.25
    top = 0.62
    xs = [0.01, 0.21, 0.41, 0.61, 0.81]
    box(ax, xs[0], top, w, h, "Phase 1  Data",
        "Kaggle cysts + Borna 2025\nMD5 / pHash / ORB+RANSAC\nduplicate groups\nStratifiedGroupKFold\n70 / 15 / 15 % by group", BLUE)
    box(ax, xs[1], top, w, h, "Standardise",
        "grey (BT.601)\ninpaint coloured overlays\nletterbox 256 x 256\nscan-sector mask", GREY)
    box(ax, xs[2], top, w, h, "Phase 2  Enhance",
        "CLAHE clip 2.0, 8x8 tiles\nthen Lee speckle filter\n7x7 (CNN input)\n15x15 (segmentation)", ORANGE)
    box(ax, xs[3], top, w, h, "Phase 3  Segment",
        "3-class Otsu (darkest)\nopening r = 3, fill holes\nwatershed on log-distance\nh-maxima, alpha = 0.1\nborder + area filters", GREEN)
    box(ax, xs[4], top, w, h, "Phase 4  Features",
        "area, rel. diameter,\nCrofton circularity, solidity,\naspect, echo ratio, CV\nKruskal-Wallis, RF baseline\n+ confound probe", YELLOW)
    for i in range(4):
        arrow(ax, (xs[i] + w, top + h / 2), (xs[i + 1], top + h / 2))

    # Phase 5: two experiments
    y5 = 0.20
    box(ax, 0.10, y5, 0.25, 0.23, "Experiment A (raw)",
        "standardised grey only\n(no CLAHE, no filter,\nannotations kept)\n3 channels = [g, g, g]", BLUE)
    box(ax, 0.40, y5, 0.25, 0.23, "Experiment B (preprocessed)",
        "B_pre  = [p, p, p]  (CLAHE + Lee 7)\nB_seg  = [p, p, mask]\nablations: B_crop, B_he, B_lee15", ORANGE)
    box(ax, 0.72, y5, 0.27, 0.23, "Phase 5  CNN + evaluation",
        "ResNet-18 (ImageNet, fine-tuned)\nSmallCNN (own, from scratch)\n3 seeds, weighted CE, AdamW\ntest: macro-F1, McNemar,\nbootstrap CI, within-source,\nGrad-CAM", PINK)
    arrow(ax, (xs[1] + w / 2, top), (0.225, y5 + 0.23))
    arrow(ax, (xs[2] + w / 2, top), (0.50, y5 + 0.23))
    arrow(ax, (xs[3] + w / 2, top), (0.58, y5 + 0.23))
    arrow(ax, (0.65, y5 + 0.115), (0.72, y5 + 0.115))
    ax.plot([0.225, 0.225, 0.80], [y5, y5 - 0.06, y5 - 0.06], color=GREY, lw=1.2)
    arrow(ax, (0.80, y5 - 0.06), (0.80, y5))
    arrow(ax, (xs[4] + w / 2, top), (0.90, y5 + 0.23), ls="--")
    ax.text(0.905, 0.52, "baseline", fontsize=7, color=GREY)
    ax.text(0.01, 0.04, "Hypothesis: B (traditional preprocessing / segmentation) gives a better multi-class CNN "
            "than A (raw).  All tuning on phantoms or training data; the test set is used once.",
            fontsize=8.2, style="italic", color=viz.TEXT_2)
    fig.suptitle("Processing pipeline and experimental design", fontweight="bold", y=0.98)
    out = cfg["paths"]["outputs"] / "phase6"
    out.mkdir(parents=True, exist_ok=True)
    viz.save(fig, out / "fig_pipeline.png")
    gradcam_crop(cfg, out)


def gradcam_crop(cfg, out) -> None:
    """Keep the column titles and the 4 cyst rows (rows 5-8) of fig_gradcam_examples.png."""
    import numpy as np
    from PIL import Image
    src = cfg["paths"]["outputs"] / "phase5" / "gradcam" / "fig_gradcam_examples.png"
    if not src.exists():
        return
    im = Image.open(src).convert("RGB"); a = np.asarray(im.convert("L"))
    rows, inside, start = [], False, 0
    for y, v in enumerate((a < 245).mean(1) > 0.5):     # bands of image panels
        if v and not inside: start, inside = y, True
        if not v and inside: rows.append((start, y)); inside = False
    head = im.crop((0, max(0, rows[0][0] - 113), im.width, rows[0][0]))
    body = im.crop((0, rows[4][0] - 24, im.width, rows[7][1] + 23))
    res = Image.new("RGB", (im.width, head.height + body.height), "white")
    res.paste(head, (0, 0)); res.paste(body, (0, head.height))
    res.save(out / "fig_gradcam_cysts.png"); print(f"  saved {out / 'fig_gradcam_cysts.png'}")


if __name__ == "__main__":
    main()
