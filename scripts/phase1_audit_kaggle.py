"""PHASE 1b - Duplication audit of the ORIGINAL Kaggle dataset (all five folders).

Answers: how many genuinely different scans does each Kaggle class contain? This is the
evidence for replacing the Kaggle Normal / PCOS / Dominant-Follicle folders by the Borna
et al. (2025) data (see docs/phase1_dataset.md).

Outputs, in outputs/phase1/kaggle_audit/:
  duplication_audit.csv        per class: files -> MD5-unique -> pHash groups -> scan groups
  orb_threshold_sweep.csv      scan-group count for several RANSAC-inlier thresholds
  fig_phash_nn_hist.png        nearest-neighbour pHash distance histogram
  fig_phash_bands.png          example pairs per pHash distance band
  fig_orb_match.png            ORB inlier matches between two "different" Kaggle PCOS files

Requires phase1_explore.py --set kaggle_audit to have been run first.
    .venv\\Scripts\\python scripts\\phase1_audit_kaggle.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.data.dedup import ORB_SIZE  # noqa: E402
from ovarian.data.grouping import assign_groups  # noqa: E402
from ovarian.utils import imread_any, set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402


def show_phash_bands(D, uniq, cfg, out_path, bands=((0, 2), (11, 25), (26, 40), (41, 60), (61, 90))):
    iu = np.triu_indices_from(D, k=1)
    d = D[iu]
    rng = np.random.default_rng(cfg["seed"])
    fig, axes = plt.subplots(2, len(bands), figsize=(2.3 * len(bands), 4.9))
    for k, (lo, hi) in enumerate(bands):
        for r in range(2):
            axes[r, k].axis("off")
        cand = np.nonzero((d >= lo) & (d <= hi))[0]
        if len(cand) == 0:
            continue
        c = rng.choice(cand)
        for r, idx in enumerate((iu[0][c], iu[1][c])):
            img = imread_any(image_path(cfg, uniq.loc[idx, "rel_path"]), cv2.IMREAD_GRAYSCALE)
            axes[r, k].imshow(img, cmap="gray")
            axes[r, k].set_title(f"{uniq.loc[idx, 'class_name']}\n{Path(uniq.loc[idx, 'rel_path']).name}",
                                 fontsize=6.5, color=viz.TEXT_2, fontweight="normal")
        axes[0, k].text(0.5, 1.32, f"distance = {d[c]} bits", transform=axes[0, k].transAxes,
                        ha="center", fontsize=9, fontweight="bold")
    fig.suptitle("Kaggle pairs per pHash Hamming-distance band (256-bit hash)", fontweight="bold", y=1.04)
    viz.save(fig, out_path)


def show_orb_match(path_a, path_b, out_path, title):
    """Draw the RANSAC-inlier ORB matches between two images (report figure)."""
    def load(p):
        return cv2.resize(imread_any(p, cv2.IMREAD_GRAYSCALE), (ORB_SIZE, ORB_SIZE), interpolation=cv2.INTER_AREA)
    a, b = load(path_a), load(path_b)
    orb = cv2.ORB_create(nfeatures=800, fastThreshold=10)
    best = None
    for name, bb in [("identity", b), ("mirrored", np.ascontiguousarray(np.fliplr(b)))]:
        ka, da = orb.detectAndCompute(a, None)
        kb, db = orb.detectAndCompute(bb, None)
        m = [x[0] for x in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
             if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(m) < 6:
            continue
        M, mask = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in m]),
                                              np.float32([kb[x.trainIdx].pt for x in m]),
                                              method=cv2.RANSAC, ransacReprojThreshold=4)
        inl = [x for x, keep in zip(m, mask.ravel()) if keep]
        if best is None or len(inl) > len(best[3]):
            best = (bb, ka, kb, inl, M, name)
    bb, ka, kb, inl, M, name = best
    vis = cv2.drawMatches(a, ka, bb, kb, inl[:60], None, matchColor=(42, 120, 214),
                          singlePointColor=None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    s = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.imshow(vis[:, :, ::-1]); ax.axis("off")
    ax.set_title(f"{title}\n{len(inl)} RANSAC inliers ({name}); fitted scale {s:.2f}, rotation {angle:.1f} deg, "
                 f"shift ({M[0, 2]:.0f}, {M[1, 2]:.0f}) px", fontsize=9)
    viz.save(fig, out_path)


def main() -> None:
    cfg = load_config(class_set="kaggle_audit_classes")
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase1" / "kaggle_audit"
    inv = pd.read_csv(out / "inventory.csv")

    uniq, D, orb, conflicts = assign_groups(inv, cfg, cfg["paths"]["outputs"] / "cache", "kaggle")
    print(f"Identical files with conflicting labels: {len(conflicts)}")

    rows, sweep = [], []
    for lab, name in enumerate(cfg["class_names"]):
        sub = uniq[uniq["label"] == lab]
        sizes = sub["group"].value_counts()
        rows.append({"class": name, "files": int((inv["label"] == lab).sum()),
                     "md5_unique": len(sub), "phash_groups": sub["phash_group"].nunique(),
                     "scan_groups": sub["group"].nunique(),
                     "largest_group_%": round(100 * sizes.max() / len(sub), 1),
                     "cross_class_groups": int((uniq.groupby("group")["label"].nunique() > 1).sum())})
        _, S = orb[lab]
        for t in [12, 16, 20, 25, 30, 40]:
            n, _ = connected_components(S >= t, directed=False)
            sweep.append({"class": name, "min_inliers": t, "scan_groups": n})
    audit = pd.DataFrame(rows)
    audit.to_csv(out / "duplication_audit.csv", index=False)
    sweep = pd.DataFrame(sweep).pivot(index="class", columns="min_inliers", values="scan_groups")
    sweep = sweep.reindex(cfg["class_names"])
    sweep.to_csv(out / "orb_threshold_sweep.csv")
    print("\n", audit.to_string(index=False))
    print("\nScan groups vs. RANSAC inlier threshold:\n", sweep.to_string())

    # ---- figures
    nn = uniq["nn_hamming"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist(nn, bins=np.arange(0, max(nn.max(), 10) + 2, 1), color=viz.CLASS_COLORS[0], edgecolor="white")
    ax.set_xlabel("Hamming distance to the nearest other image (bits, of 256)")
    ax.set_ylabel("Images")
    ax.set_title("Kaggle: every MD5-unique image has a near-identical twin")
    viz.save(fig, out / "fig_phash_nn_hist.png")
    show_phash_bands(D, uniq, cfg, out / "fig_phash_bands.png")

    # two Kaggle PCOS files that pHash considers far apart but ORB links
    lab = cfg["class_names"].index("PCOS")
    rep_paths, S = orb[lab]
    row_of = {p: i for i, p in enumerate(uniq["rel_path"])}
    rep_idx = np.array([row_of[p] for p in rep_paths])
    sub_D = D[np.ix_(rep_idx, rep_idx)]
    cand = np.argwhere((S >= 100) & (sub_D >= 60))
    i, j = cand[0]
    show_orb_match(image_path(cfg, uniq.loc[rep_idx[i], "rel_path"]),
                   image_path(cfg, uniq.loc[rep_idx[j], "rel_path"]), out / "fig_orb_match.png",
                   f"Kaggle PCOS: {Path(uniq.loc[rep_idx[i], 'rel_path']).name} vs "
                   f"{Path(uniq.loc[rep_idx[j], 'rel_path']).name} (pHash distance {sub_D[i, j]} bits)")


if __name__ == "__main__":
    main()
