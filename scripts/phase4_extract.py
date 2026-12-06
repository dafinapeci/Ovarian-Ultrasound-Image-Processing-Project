"""PHASE 4b - Extract object- and image-level features for every image of the project data.

Feature EXTRACTION is deterministic and has no fitted parameters, so it is run on all splits.
Any ANALYSIS or model fitting (phase4_analysis.py) uses the training split only; the test
split is reserved for the final comparison in Phase 5.

Per image: preprocess (segmentation variant: CLAHE 2/8x8 -> Lee 15x15) -> segment (Phase 3)
-> regionprops features on the labels, echo features on the standardised grey image.
Outputs: outputs/phase4/features_objects.csv, features_images.csv
    .venv\\Scripts\\python scripts\\phase4_extract.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.features.geometry import image_features, object_features  # noqa: E402
from ovarian.preprocessing.pipeline import params_from_config, preprocess  # noqa: E402
from ovarian.segmentation.pipeline import segment  # noqa: E402
from ovarian.utils import imread_any, set_seed  # noqa: E402


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    out = cfg["paths"]["outputs"] / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(cfg["paths"]["splits"] / "all.csv")
    pre = params_from_config(cfg, for_segmentation=True)

    obj_rows, img_rows = [], []
    t0 = time.perf_counter()
    for _, r in tqdm(data.iterrows(), total=len(data), desc="Features"):
        raw = imread_any(image_path(cfg, r["rel_path"]))
        pp = preprocess(raw, pre)
        labels = segment(pp["final"], pp["sector"], cfg["segmentation"])["labels"]
        objs = object_features(labels, pp["standardized"], pp["sector"])
        meta = {k: r[k] for k in ("rel_path", "source", "label", "class_name", "group", "group_rep", "split")}
        obj_rows += [{**meta, **o} for o in objs]
        img_rows.append({**meta, **image_features(objs, pp["sector"], pp["valid"], pp["standardized"],
                                                  raw.shape[:2])})
    sec = time.perf_counter() - t0
    objs_df, imgs_df = pd.DataFrame(obj_rows), pd.DataFrame(img_rows)
    objs_df.to_csv(out / "features_objects.csv", index=False)
    imgs_df.to_csv(out / "features_images.csv", index=False)
    print(f"{len(imgs_df)} images, {len(objs_df)} objects, {1000 * sec / len(imgs_df):.0f} ms/image")
    print("Images without any object, per class:\n",
          imgs_df[imgs_df["n_objects"] == 0].groupby("class_name").size().to_string())


if __name__ == "__main__":
    main()
