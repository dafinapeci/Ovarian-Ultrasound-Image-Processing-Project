"""PHASE 1c - Leakage-safe train / validation / test split of the PROJECT data.

Steps
  1. three-stage grouping (MD5 -> pHash -> ORB+RANSAC), see src/ovarian/data/grouping.py
  2. groups that contain more than one label are reported and removed (label conflict)
  3. stratified GROUP split, about 70 / 15 / 15 %, seed from config
  4. verification:
       a. no group id appears in two splits
       b. no file content (MD5) appears in two splits
       c. smallest pHash distance between a test/val image and any training image
       d. largest ORB inlier count between a test/val image and a training image of the
          same class (must stay below the linking threshold)

Outputs: data/splits/{train,val,test,all}.csv and outputs/phase1/project/split_*.{csv,json,png}

Requires phase1_explore.py --set project to have been run first.
    .venv\\Scripts\\python scripts\\phase1_split.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import load_config  # noqa: E402
from ovarian.data.grouping import assign_groups  # noqa: E402
from ovarian.data.split import assert_no_group_leakage, stratified_group_split  # noqa: E402
from ovarian.utils import set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

SPLITS = ["train", "val", "test"]


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase1" / "project"
    names = cfg["class_names"]
    inv = pd.read_csv(out / "inventory.csv")

    # ---- 1. grouping
    uniq, D, orb, conflicts = assign_groups(inv, cfg, cfg["paths"]["outputs"] / "cache", "project")
    print(f"{len(inv)} files -> {len(uniq)} MD5-unique images "
          f"({len(conflicts)} files dropped: identical content under different labels)")
    dup = uniq[uniq["n_copies"] > 1]
    print("Images that had exact copies (kept once), per class:\n",
          dup.groupby("class_name")["n_copies"].agg(["size", "max"]).to_string())

    # ---- 2. cross-class groups
    n_lab = uniq.groupby("group")["label"].nunique()
    bad = n_lab[n_lab > 1].index
    print(f"Groups: {uniq['group'].nunique()}  (cross-class groups: {len(bad)})")
    if len(bad):
        uniq[uniq["group"].isin(bad)].to_csv(out / "dropped_cross_class.csv", index=False)
        uniq = uniq[~uniq["group"].isin(bad)].copy()

    # ---- 3. split
    uniq = uniq.reset_index(drop=True)
    uniq["split"] = stratified_group_split(uniq, cfg["split"]["test_frac"], cfg["split"]["val_frac"],
                                           cfg["seed"])

    # One representative image per group (first in file order). Mirrored / shifted copies of
    # one scan are useful extra TRAINING views, but at evaluation time they would count the
    # same scan several times; metrics on val/test are therefore computed on representatives.
    uniq["group_rep"] = ~uniq.duplicated("group", keep="first")

    # ---- 4. verification
    assert_no_group_leakage(uniq)                                                    # (a)
    m = inv.merge(uniq[["md5", "split"]], on="md5")
    assert m.groupby("md5")["split"].nunique().max() == 1                            # (b)

    h = uniq["hash_idx"].to_numpy()
    tr = (uniq["split"] == "train").to_numpy()
    checks = {}
    for s in ["val", "test"]:
        sel = (uniq["split"] == s).to_numpy()
        checks[f"min_phash_bits_{s}_to_train"] = int(D[np.ix_(h[sel], h[tr])].min())   # (c)
    # (d) the ORB matrices hold one representative per pHash group; look up each
    #     representative's split by its path (images removed in step 2 count as "dropped")
    split_of_path = dict(zip(uniq["rel_path"], uniq["split"]))
    max_inl = {"val": 0, "test": 0}
    for _, (rep_paths, S) in orb.items():
        sp = np.array([split_of_path.get(p, "dropped") for p in rep_paths])
        for s in ["val", "test"]:
            a, b = sp == s, sp == "train"
            if a.any() and b.any():
                max_inl[s] = max(max_inl[s], int(S[np.ix_(a, b)].max()))            # (d)
    checks.update({f"max_orb_inliers_{s}_to_train": v for s, v in max_inl.items()})
    checks["orb_link_threshold"] = cfg["dedup"]["orb_min_inliers"]
    print("Leakage checks:", json.dumps(checks))

    # ---- save
    split_dir = cfg["paths"]["splits"]
    split_dir.mkdir(parents=True, exist_ok=True)
    cols = ["rel_path", "source", "label", "class_name", "group", "group_rep", "split", "width",
            "height", "md5", "n_copies", "phash_group", "nn_hamming"]
    uniq[cols].to_csv(split_dir / "all.csv", index=False)
    for s in SPLITS:
        uniq.loc[uniq["split"] == s, cols].to_csv(split_dir / f"{s}.csv", index=False)

    img_tab = pd.crosstab(uniq["class_name"], uniq["split"]).reindex(index=names, columns=SPLITS)
    grp_tab = (uniq.groupby(["class_name", "split"])["group"].nunique().unstack()
               .reindex(index=names, columns=SPLITS))
    table = pd.concat({"images": img_tab, "groups": grp_tab}, axis=1)
    table.loc["Total"] = table.sum()
    table["images", "total"] = table["images"].sum(axis=1)
    table.to_csv(out / "split_summary.csv")
    print("\nSplit summary:\n", table.to_string())

    (out / "split_meta.json").write_text(json.dumps({
        "seed": cfg["seed"], "phash_max_hamming": cfg["dedup"]["phash_max_hamming"],
        "orb_min_inliers": cfg["dedup"]["orb_min_inliers"], "files": len(inv),
        "md5_unique": int(len(uniq) + len(bad)), "cross_class_groups_dropped": int(len(bad)),
        "final_images": len(uniq), "groups": int(uniq["group"].nunique()), **checks,
    }, indent=2))

    # ---- figure: grouped bars, one per split per class
    fig, ax = plt.subplots(figsize=(7, 3.3))
    x = np.arange(len(names))
    w = 0.26
    for k, s in enumerate(SPLITS):
        vals = img_tab[s].to_numpy()
        bars = ax.bar(x + (k - 1) * w, vals, w * 0.92, color=viz.CLASS_COLORS[k], label=s.capitalize(),
                      edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center", fontsize=7, color=viz.TEXT_2)
    ax.set_xticks(x, names)
    ax.set_ylabel("Images")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Leakage-safe stratified group split (project data)")
    viz.save(fig, out / "fig_split.png")


if __name__ == "__main__":
    main()
