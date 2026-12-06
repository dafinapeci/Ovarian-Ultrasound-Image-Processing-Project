"""PHASE 1a - Dataset exploration (inventory + descriptive figures).

    --set project       the hybrid project data (default)
    --set kaggle_audit  all five folders of the original Kaggle dataset

Outputs, in outputs/phase1/<set>/:
  inventory.csv          one row per image (resolution, channels, intensity, md5)
  class_summary.csv      per-class counts and resolution / intensity statistics
  environment.json       software / hardware versions (report §Implementation)
  fig_class_distribution.png, fig_resolutions.png, fig_samples.png, fig_intensity.png

Run from the project root:
    .venv\\Scripts\\python scripts\\phase1_explore.py --set project
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.data.inventory import build_inventory  # noqa: E402
from ovarian.utils import environment_report, imread_any, set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

SETS = {"project": "classes", "kaggle_audit": "kaggle_audit_classes"}
TITLES = {"project": "project data (hybrid)", "kaggle_audit": "original Kaggle dataset"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS, default="project")
    args = ap.parse_args()

    cfg = load_config(class_set=SETS[args.set])
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase1" / args.set
    out.mkdir(parents=True, exist_ok=True)
    names = cfg["class_names"]

    # ---------------------------------------------------------------- inventory
    inv = build_inventory(cfg)
    inv.to_csv(out / "inventory.csv", index=False)
    print(f"\nImages: {len(inv)}   unreadable: {(~inv['readable']).sum()}")

    summary = inv.groupby("class_name", sort=False).agg(
        source=("source", "first"),
        images=("rel_path", "size"),
        distinct_md5=("md5", "nunique"),
        width_min=("width", "min"), width_median=("width", "median"), width_max=("width", "max"),
        height_min=("height", "min"), height_median=("height", "median"), height_max=("height", "max"),
        n_resolutions=("aspect", lambda s: inv.loc[s.index, ["width", "height"]].drop_duplicates().shape[0]),
        colored_imgs=("colored_pixel_frac", lambda s: int((s > 0.001).sum())),
        mean_intensity=("mean_intensity", "mean"),
        std_intensity=("std_intensity", "mean"),
        file_kb_mean=("file_kb", "mean"),
    )
    summary["percent"] = 100 * summary["images"] / summary["images"].sum()
    summary.round(2).to_csv(out / "class_summary.csv")
    print("\nPer-class summary:\n", summary.round(1).to_string())

    env = environment_report()
    (out / "environment.json").write_text(json.dumps(env, indent=2))

    # ---------------------------------------------------------------- class distribution
    counts = inv["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.bar(names, counts.values, color=[viz.class_color(i) for i in counts.index],
                  width=0.62, edgecolor="white", linewidth=2)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + counts.max() * 0.01,
                f"{v}\n({100 * v / len(inv):.1f}%)", ha="center", va="bottom", fontsize=8.5,
                color=viz.TEXT_2)
    ax.set_ylabel("Number of image files")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Class distribution: {TITLES[args.set]}")
    viz.save(fig, out / "fig_class_distribution.png")

    # ---------------------------------------------------------------- resolutions
    fig, ax = plt.subplots(figsize=(6.5, 4))
    rng = np.random.default_rng(cfg["seed"])
    for lab, name in enumerate(names):
        sub = inv[inv["label"] == lab]
        jitter = rng.normal(0, 2, size=(len(sub), 2))       # separate overlapping points
        ax.scatter(sub["width"] + jitter[:, 0], sub["height"] + jitter[:, 1], s=10, alpha=0.55,
                   color=viz.class_color(lab), label=name, edgecolors="none")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("Image resolutions (small jitter added)")
    ax.legend(markerscale=2, fontsize=8, loc="best")
    viz.save(fig, out / "fig_resolutions.png")

    # ---------------------------------------------------------------- sample grid
    per_class = 5
    fig, axes = plt.subplots(len(names), per_class, figsize=(2.1 * per_class, 2.0 * len(names)))
    for lab, name in enumerate(names):
        sub = inv[inv["label"] == lab].sample(per_class, random_state=cfg["seed"])
        for k, (_, row) in enumerate(sub.iterrows()):
            ax = axes[lab, k]
            img = imread_any(image_path(cfg, row["rel_path"]))
            if img.ndim == 3:
                img = img[:, :, ::-1]                       # OpenCV BGR -> RGB for display
            ax.imshow(img, cmap="gray")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(Path(row["rel_path"]).name, fontsize=6.5, color=viz.TEXT_2,
                         fontweight="normal")
            if k == 0:
                ax.set_ylabel(name, fontsize=9, color=viz.TEXT)
    fig.suptitle(f"Random samples per class: {TITLES[args.set]} (seed {cfg['seed']})",
                 fontweight="bold")
    fig.tight_layout()
    viz.save(fig, out / "fig_samples.png")

    # ---------------------------------------------------------------- intensity
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col, title in [(axes[0], "mean_intensity", "Mean grey level (brightness)"),
                           (axes[1], "std_intensity", "Std. of grey level (global contrast)")]:
        data = [inv.loc[inv["label"] == lab, col] for lab in range(len(names))]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={"color": viz.TEXT, "linewidth": 1.2})
        for patch, lab in zip(bp["boxes"], range(len(names))):
            patch.set_facecolor(viz.class_color(lab)); patch.set_alpha(0.75)
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(names) + 1), [n.replace(" ", "\n") for n in names], fontsize=8)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Grey level (0-255)")
    fig.tight_layout()
    viz.save(fig, out / "fig_intensity.png")


if __name__ == "__main__":
    main()
