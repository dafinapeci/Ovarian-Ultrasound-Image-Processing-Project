"""PHASE 5d - Where do the CNNs look? Grad-CAM, qualitative and QUANTITATIVE.

For every test representative and every available seed-42 checkpoint:
  * Grad-CAM map of the predicted class (last convolutional stage)
  * share of the map's mass on: letterbox PADDING, the area OUTSIDE the scan sector (black
    background, rulers, text), and the segmented follicles / cysts
  * the same regions' share of the image AREA, so that
        enrichment = mass share / area share     (> 1: looked at more than its size)
If a network relies on the padding bars or background graphics to recognise the source,
its padding / outside share is high. Outputs: outputs/phase5/gradcam/
    .venv\\Scripts\\python scripts\\phase5_gradcam.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.models.data import UltrasoundDataset, cache_path  # noqa: E402
from ovarian.models.evaluate import GradCAM  # noqa: E402
from ovarian.models.nets import build_model, gradcam_target  # noqa: E402
from ovarian.preprocessing.standardize import standardize  # noqa: E402
from ovarian.utils import imread_any, set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

SEED = 42
FIG_VARIANTS = ["A_raw", "B_pre", "B_crop"]


def regions(cfg, rel_path: str, geometry: str) -> dict:
    st = standardize(imread_any(image_path(cfg, rel_path)), cfg["preprocess"]["size"], True, geometry)
    pad = st["valid"] == 0
    outside = (st["valid"] > 0) & (st["sector"] == 0)
    if geometry == "letterbox":               # segmentation mask = blue channel of the B_seg cache
        seg = cv2.imread(str(cache_path(cfg, "B_seg", rel_path)))[:, :, 0] > 127
    else:                                     # (the mask was cached for letterbox geometry only)
        seg = np.zeros_like(pad)
    return {"padding": pad, "outside_sector": outside, "structures": seg}


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    names = cfg["class_names"]
    out = cfg["paths"]["outputs"] / "phase5" / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(cfg["paths"]["splits"] / "test.csv")
    test = test[test["group_rep"]].sort_values("rel_path").reset_index(drop=True)
    size = cfg["phase5"]["image_size"]
    rows, maps = [], {}
    for m_name, mc in cfg["phase5"]["models"].items():
        for v in mc["variants"]:
            ck = cfg["paths"]["outputs"] / "checkpoints" / f"{m_name}_{v}_s{SEED}.pt"
            if not ck.exists():
                continue
            geometry = cfg["phase5"]["variants"][v].get("geometry", "letterbox")
            model = build_model(m_name, len(names))
            model.load_state_dict(torch.load(ck, weights_only=True))
            cam_fn = GradCAM(model, gradcam_target(model, m_name))
            ds = UltrasoundDataset(test, cfg, v, train=False, size=size)
            for i in range(len(ds)):
                x, y, _ = ds[i]
                cam, pred = cam_fn(x[None])
                cam = cv2.resize(cam, (cfg["preprocess"]["size"],) * 2, interpolation=cv2.INTER_LINEAR)
                reg = regions(cfg, test.loc[i, "rel_path"], geometry)
                total = cam.sum() + 1e-12
                row = {"model": m_name, "variant": v, "rel_path": test.loc[i, "rel_path"],
                       "class_name": test.loc[i, "class_name"], "correct": int(pred == y)}
                for k, r in reg.items():
                    row[f"{k}_mass"] = float(cam[r].sum() / total)
                    row[f"{k}_area"] = float(r.mean())
                rows.append(row)
                maps[(m_name, v, i)] = cam
            print(f"Grad-CAM done: {m_name} {v}")
    df = pd.DataFrame(rows)
    if df.empty:
        print("no seed-42 checkpoints yet")
        return
    df.to_csv(out / "gradcam_regions.csv", index=False)
    agg = df.groupby(["model", "variant"])[[c for c in df.columns if c.endswith(("_mass", "_area"))]].mean()
    for k in ("padding", "outside_sector", "structures"):
        agg[f"{k}_enrichment"] = agg[f"{k}_mass"] / agg[f"{k}_area"].replace(0, np.nan)
    agg.round(4).to_csv(out / "gradcam_summary.csv")
    print("\nShare of Grad-CAM mass vs share of image area (test representatives):\n",
          agg[["padding_mass", "padding_area", "outside_sector_mass", "outside_sector_area",
               "structures_mass", "structures_area"]].round(3).to_string())

    # figure: ResNet-18, 2 test images per class, input + CAM overlays per variant
    m_name = "resnet18"
    vs = [v for v in FIG_VARIANTS if (m_name, v, 0) in maps]
    if not vs:
        return
    picks = [int(i) for c in range(len(names)) for i in test.index[test["label"] == c][:2]]
    fig, axes = plt.subplots(len(picks), len(vs), figsize=(2.3 * len(vs), 2.3 * len(picks)))
    for r_i, i in enumerate(picks):
        for c_i, v in enumerate(vs):
            img = cv2.imread(str(cache_path(cfg, v, test.loc[i, "rel_path"])), cv2.IMREAD_GRAYSCALE)
            ax = axes[r_i, c_i]
            ax.imshow(img, cmap="gray")
            ax.imshow(maps[(m_name, v, i)], cmap="jet", alpha=0.4, vmin=0, vmax=1)
            ok = df[(df["model"] == m_name) & (df["variant"] == v) & (df["rel_path"] == test.loc[i, "rel_path"])]["correct"].iloc[0]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if r_i == 0:
                ax.set_title(v, fontsize=9)
            if c_i == 0:
                ax.set_ylabel(test.loc[i, "class_name"], fontsize=8)
            ax.text(4, 14, "correct" if ok else "wrong", color="white" if ok else "#ff8080", fontsize=7)
    fig.suptitle("Grad-CAM, ResNet-18 seed 42 (test scans)", fontweight="bold", y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    viz.save(fig, out / "fig_gradcam_examples.png")


if __name__ == "__main__":
    main()
