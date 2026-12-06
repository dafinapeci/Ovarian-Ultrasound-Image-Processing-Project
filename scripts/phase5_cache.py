"""PHASE 5a - Build the cached CNN input images for every variant (configs -> phase5.variants).

Writes outputs/cache/phase5/<variant>/<image>.png (256x256x3) for all 1,195 images, and a
contact sheet outputs/phase5/fig_input_variants.png (one example per class x variant).
Existing files are skipped, so the script can be re-run after adding a variant.
    .venv\\Scripts\\python scripts\\phase5_cache.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.models.data import cache_path, make_input  # noqa: E402
from ovarian.utils import imread_any, set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    data = pd.read_csv(cfg["paths"]["splits"] / "all.csv")
    variants = cfg["phase5"]["variants"]
    for _, r in tqdm(data.iterrows(), total=len(data), desc="Caching inputs"):
        todo = [v for v in variants if not cache_path(cfg, v, r["rel_path"]).exists()]
        if not todo:
            continue
        raw = imread_any(image_path(cfg, r["rel_path"]))
        for v in todo:
            p = cache_path(cfg, v, r["rel_path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            img = make_input(raw, variants[v], cfg)
            cv2.imwrite(str(p), img[:, :, ::-1])                      # RGB -> BGR for OpenCV

    # contact sheet: first TRAIN image of each class, every variant
    names = cfg["class_names"]
    ex = data[data["split"] == "train"].groupby("label").head(1).sort_values("label")
    fig, axes = plt.subplots(len(names), len(variants), figsize=(2.0 * len(variants), 2.05 * len(names)))
    for i, (_, r) in enumerate(ex.iterrows()):
        for j, v in enumerate(variants):
            img = cv2.imread(str(cache_path(cfg, v, r["rel_path"])))[:, :, ::-1]
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(v, fontsize=9)
            if j == 0:
                ax.set_ylabel(names[r["label"]], fontsize=8.5)
    fig.suptitle("CNN input variants (seg: mask in the blue channel)", fontweight="bold")
    fig.tight_layout()
    out = cfg["paths"]["outputs"] / "phase5"
    out.mkdir(parents=True, exist_ok=True)
    viz.save(fig, out / "fig_input_variants.png")
    n = {v: len(list((cfg["paths"]["outputs"] / "cache" / "phase5" / v).glob("*.png"))) for v in variants}
    print("cached images per variant:", n)


if __name__ == "__main__":
    main()
