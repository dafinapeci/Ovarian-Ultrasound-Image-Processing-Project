r"""
OVARIAN ULTRASOUND PROJECT
DAFINA PECI 22118080094

Run one experiment like this (from the project folder):
    .venv\Scripts\python demo\experiments.py phase2_phantom

The list of experiments (in the order i did them):
    phase1_explore      look at the data (sizes, colours, brightness)
    phase1_audit        check the original Kaggle data for copies
    phase1_split        find copy groups and make the train / val / test split
    phase2_phantom      which speckle filter and which CLAHE, on fake ovaries (phantoms)
    phase2_real         the same checks on 100 real training images
    phase3_phantom      tune the segmentation on phantoms
    phase3_real         segmentation on 100 real training images
    phase4_validation   are the features measured right?
    phase4_extract      features of all 1195 images
    phase4_analysis     statistics and simple classifiers (training data only)
    phase5_cache        make the CNN input images
    phase5_train        train the networks (takes hours)
    phase5_evaluate     test results, statistics (uses the TEST set)
    phase5_gradcam      where do the networks look?
    phase6_robustness   damaged images: is B more robust than A?

Everything is saved in outputs/simple_version/ so the real results of the report (outputs/phase1 to phase6) stay as they are.
"""
import sys
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal, mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.measure import regionprops

from ovarian_project import *     # all my methods

plt.switch_backend("Agg")          # only save figures, no windows


def show(table, title):
    print("\n" + title)
    print(table.to_string())


def first_existing(*files):
    # use my new file if it exists, else the one from the report
    for f in files:
        if f.exists():
            return f
    return files[-1]


# =====================================================================================
# PHASE 1  DATA
# =====================================================================================

def phase1_explore(which="project"):
    classes = CLASSES if which == "project" else KAGGLE_AUDIT_CLASSES
    out = OUTPUT / "phase1" / which
    out.mkdir(parents=True, exist_ok=True)
    inv = make_inventory(classes)
    inv.to_csv(out / "inventory.csv", index=False)
    print("images:", len(inv), " unreadable:", int((~inv["readable"]).sum()))

    summary = inv.groupby("class_name", sort=False).agg(
        source=("source", "first"),
        images=("rel_path", "size"),
        different_md5=("md5", "nunique"),
        width_median=("width", "median"),
        height_median=("height", "median"),
        colored_images=("colored_pixel_frac", lambda s: int((s > 0.001).sum())),
        mean_brightness=("mean_intensity", "mean"),
        file_kb=("file_kb", "mean"))
    summary.round(2).to_csv(out / "class_summary.csv")
    show(summary.round(1), "per class:")

    # figure: 5 random images of every class
    fig, axes = plt.subplots(len(classes), 5, figsize=(10.5, 2.0 * len(classes)))
    for number, (name, _, _) in enumerate(classes):
        sample = inv[inv["label"] == number].sample(5, random_state=SEED)
        for k, rel in enumerate(sample["rel_path"]):
            img = read_image(image_path(rel))
            if img.ndim == 3:
                img = img[:, :, ::-1]
            axes[number, k].imshow(img, cmap="gray")
            axes[number, k].set_xticks([])
            axes[number, k].set_yticks([])
            axes[number, k].set_title(rel.split("/")[-1], fontsize=6)
            if k == 0:
                axes[number, k].set_ylabel(name)
    fig.tight_layout()
    save_figure(fig, out / "fig_samples.png")


def phase1_audit():
    out = OUTPUT / "phase1" / "kaggle_audit"
    out.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(first_existing(out / "inventory.csv",
                                     RESULTS / "phase1" / "kaggle_audit" / "inventory.csv"))
    if not (KAGGLE_FOLDER / "healthy").exists():
        raise SystemExit("This step needs the full Kaggle dataset (link in README.md).")
    unique, D, orb, conflicts = find_groups(inv, KAGGLE_AUDIT_CLASSES, "kaggle")
    rows = []
    sweep = []
    for number, (name, _, _) in enumerate(KAGGLE_AUDIT_CLASSES):
        part = unique[unique["label"] == number]
        rows.append({"class": name, "files": int((inv["label"] == number).sum()),
                     "md5_unique": len(part), "phash_groups": part["phash_group"].nunique(),
                     "scan_groups": part["group"].nunique()})
        _, S = orb[number]
        for t in [12, 16, 20, 25, 30, 40]:
            n, _ = connected_components(S >= t, directed=False)
            sweep.append({"class": name, "min_inliers": t, "scan_groups": n})
    audit = pd.DataFrame(rows)
    audit.to_csv(out / "duplication_audit.csv", index=False)
    show(audit, "copies in the original Kaggle data:")
    sweep = pd.DataFrame(sweep).pivot(index="class", columns="min_inliers", values="scan_groups")
    show(sweep, "scan groups for different ORB thresholds (the result does not depend on it):")


def phase1_split():
    out = OUTPUT / "phase1" / "project"
    out.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(first_existing(out / "inventory.csv",
                                     RESULTS / "phase1" / "project" / "inventory.csv"))
    unique, D, orb, conflicts = find_groups(inv, CLASSES, "project")
    print(f"{len(inv)} files -> {len(unique)} different images -> {unique['group'].nunique()} groups")

    # groups with 2 different classes would be strange. remove them (there are none)
    labels_per_group = unique.groupby("group")["label"].nunique()
    bad = labels_per_group[labels_per_group > 1].index
    unique = unique[~unique["group"].isin(bad)].reset_index(drop=True)

    unique["split"] = split_by_groups(unique)
    # one image per group is the "representative". val and test scores use only these
    unique["group_rep"] = ~unique.duplicated("group", keep="first")

    # ----- the 4 leakage checks -----
    check_no_leakage(unique)                                                      # a
    merged = inv.merge(unique[["md5", "split"]], on="md5")
    assert merged.groupby("md5")["split"].nunique().max() == 1                    # b
    h = unique["hash_idx"].to_numpy()
    train = (unique["split"] == "train").to_numpy()
    for s in ["val", "test"]:
        part = (unique["split"] == s).to_numpy()
        print(f"closest {s} -> train pair: {int(D[np.ix_(h[part], h[train])].min())} bits"
              f"  (link limit {PHASH_MAX_BITS})")                                 # c
    split_of = dict(zip(unique["rel_path"], unique["split"]))
    for s in ["val", "test"]:
        most = 0
        for _, (rep_paths, S) in orb.items():
            sp = np.array([split_of.get(p, "dropped") for p in rep_paths])
            a = sp == s
            b = sp == "train"
            if a.any() and b.any():
                most = max(most, int(S[np.ix_(a, b)].max()))
        print(f"strongest ORB match {s} -> train: {most} inliers  (link limit {ORB_MIN_INLIERS})")   # d

    columns = ["rel_path", "source", "label", "class_name", "group", "group_rep", "split", "width",
               "height", "md5", "n_copies", "phash_group", "nn_hamming"]
    folder = OUTPUT / "phase1" / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    unique[columns].to_csv(folder / "all.csv", index=False)
    table = pd.crosstab(unique["class_name"], unique["split"]).reindex(index=CLASS_NAMES)
    show(table, "images per class and split:")

    # is it the same split as the one used in the report?
    old = load_split("all").set_index("rel_path")["split"]
    new = unique.set_index("rel_path")["split"]
    print("same split as data/splits:", bool((old.reindex(new.index) == new).all()))


# =====================================================================================
# PHASE 2  PREPROCESSING
# =====================================================================================

def cyst_regions(labels, ovary):
    # inside of the cysts (2 px away from the edge) and a ring of tissue 3 to 9 px around them
    cyst = (labels > 0).astype(np.uint8)
    inner = cv2.erode(cyst, np.ones((5, 5), np.uint8))
    ring = cv2.dilate(cyst, np.ones((19, 19), np.uint8)) & ~cv2.dilate(cyst, np.ones((7, 7), np.uint8))
    ring = ring & ovary.astype(np.uint8)
    stroma = ovary.astype(np.uint8) & (1 - cv2.dilate(cyst, np.ones((7, 7), np.uint8)))
    stroma = cv2.erode(stroma, np.ones((9, 9), np.uint8))
    return inner, ring, stroma


def setting_name(name, params):
    return name + "(" + ",".join(f"{k}={v}" for k, v in params.items()) + ")"


def phase2_phantom():
    out = OUTPUT / "phase2" / "phantom"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    # 20 phantoms, each with weak (0.6) and full (1.0) speckle
    phantoms = []
    for i in range(20):
        clean, labels, ovary = make_phantom(seed=SEED + i)
        noisy = {}
        for s in (0.6, 1.0):
            noisy[s] = to_u8(add_speckle(clean, s, seed=SEED + i))
        phantoms.append((to_u8(clean), labels, ovary, noisy))

    # ----- E1: every filter with every setting -----
    rows = []
    for name, (fn, grid) in FILTERS.items():
        for params in grid:
            for i, (clean, labels, ovary, noisy) in enumerate(phantoms):
                for s in (0.6, 1.0):
                    t0 = time.perf_counter()
                    result = fn(noisy[s], **params)
                    ms = (time.perf_counter() - t0) * 1000
                    rows.append({"filter": name, "config": setting_name(name, params), "strength": s,
                                 "psnr": psnr(clean, result), "ssim": ssim(clean, result),
                                 "epi": epi(clean, result), "ms": ms})
    for clean, labels, ovary, noisy in phantoms:
        for s in (0.6, 1.0):
            rows.append({"filter": "none", "config": "none", "strength": s, "psnr": psnr(clean, noisy[s]),
                         "ssim": ssim(clean, noisy[s]), "epi": epi(clean, noisy[s]), "ms": 0.0})
    e1 = pd.DataFrame(rows)
    # score Q = SSIM x EPI. SSIM alone liked a blur that kills edges, EPI alone likes doing nothing
    e1["q"] = e1["ssim"] * e1["epi"]
    full = e1[e1["strength"] == 1.0].groupby(["filter", "config"])[["psnr", "ssim", "epi", "q", "ms"]].mean()
    best = full.reset_index().sort_values("q", ascending=False).groupby("filter").head(1).set_index("filter")
    best = best.loc[["none", "gaussian", "median", "bilateral", "lee", "frost", "nlm"]]
    best.round(4).to_csv(out / "e1_best_per_filter.csv")
    show(best.round(3), "E1 best setting of every filter (full speckle, mean of 20 phantoms):")

    # ----- E2: order of operations, CLAHE 2 / 8x8 and Lee 7 or Lee 17 -----
    rows = []
    for win in (7, 17):
        for i, (clean, labels, ovary, noisy) in enumerate(phantoms):
            inner, ring, stroma = cyst_regions(labels, ovary)
            g = noisy[1.0]
            versions = {
                "raw": g,
                "CLAHE only": clahe_opencv(g, 2.0, 8),
                "filter only": lee(g, win=win),
                "filter -> CLAHE": clahe_opencv(lee(g, win=win), 2.0, 8),
                "CLAHE -> filter": lee(clahe_opencv(g, 2.0, 8), win=win),
                "global HE -> filter": lee(global_he(g), win=win),
            }
            for order, img in versions.items():
                rows.append({"window": win, "order": order, "cnr": cnr(img, inner, ring),
                             "stroma_cv": cv_region(img, stroma), "depth_uneven": depth_unevenness(img, stroma),
                             "otsu_dice": otsu_dice(img, labels > 0, ovary)})
    e2 = pd.DataFrame(rows).groupby(["window", "order"], sort=False).mean().round(3)
    e2.to_csv(out / "e2_order.csv")
    show(e2, "E2 order of operations:")

    # ----- E3: CLAHE clip and tiles, with Lee windows -----
    rows = []
    for clean, labels, ovary, noisy in phantoms:
        inner, ring, stroma = cyst_regions(labels, ovary)
        g = noisy[1.0]
        for win in (5, 7, 11, 15, 21):
            for tiles in (4, 8, 16):
                for clip in (0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
                    if clip == 0:
                        img = lee(g, win=win)
                    else:
                        img = lee(clahe_opencv(g, clip, tiles), win=win)
                    rows.append({"win": win, "tiles": tiles, "clip": clip, "cnr": cnr(img, inner, ring),
                                 "stroma_cv": cv_region(img, stroma), "otsu_dice": otsu_dice(img, labels > 0, ovary)})
    e3 = pd.DataFrame(rows).groupby(["win", "tiles", "clip"]).mean().round(4)
    e3.to_csv(out / "e3_clahe_sweep.csv")
    show(e3.loc[7].loc[8], "E3 Lee 7, 8x8 tiles, different clip values:")

    # figure: the filters on phantom 0
    clean, labels, ovary, noisy = phantoms[0]
    g = noisy[1.0]
    panels = [("clean", clean), ("speckle", g)]
    for name in ["gaussian", "median", "bilateral", "lee", "frost", "nlm"]:
        fn, grid = FILTERS[name]
        params = next(p for p in grid if setting_name(name, p) == best.loc[name, "config"])
        panels.append((best.loc[name, "config"], fn(g, **params)))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.6))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, out / "fig_phantom_filters.png")


def fixed_regions(g, sector):
    # dark objects and a tissue ring around them, found ONCE per image,
    # so every method is scored on the same pixels
    smooth = lee(g, win=15)
    values = smooth[sector > 0]
    if values.size < 500:
        return None
    t, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((smooth <= t) & (sector > 0)).astype(np.uint8)
    inner_sector = cv2.erode(sector, np.ones((15, 15), np.uint8))
    n, parts, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    keep = np.zeros_like(dark)
    for i in range(1, n):
        piece = parts == i
        if stats[i, cv2.CC_STAT_AREA] >= 60 and (inner_sector[piece] > 0).all():
            keep[piece] = 1
    if keep.sum() < 60:
        return None
    inner = cv2.erode(keep, np.ones((5, 5), np.uint8))
    ring = (cv2.dilate(keep, np.ones((19, 19), np.uint8)) & ~cv2.dilate(keep, np.ones((7, 7), np.uint8))
            & (sector > 0) & (1 - dark))
    if inner.sum() < 20 or ring.sum() < 50:
        return None
    return inner, ring


def training_sample():
    # 20 training scans of every class (always the same ones). val and test are never used here
    train = load_split("train")
    parts = []
    for _, d in train[train["group_rep"]].groupby("label"):
        parts.append(d.sample(min(20, len(d)), random_state=SEED))
    return pd.concat(parts)


def phase2_real():
    out = OUTPUT / "phase2" / "real"
    out.mkdir(parents=True, exist_ok=True)
    sample = training_sample()
    images = []
    for _, r in sample.iterrows():
        raw = read_image(image_path(r["rel_path"]))
        images.append((r, raw, standardize(raw)))
    print("sample:", len(images), "training images")

    # ----- R1: filters -----
    best_settings = {"gaussian": {"sigma": 0.8}, "median": {"k": 7},
                     "bilateral": {"d": 11, "sigma_color": 80, "sigma_space": 5.5},
                     "lee": {"win": 7}, "frost": {"win": 9, "damping": 0.5}, "nlm": {"h": 20}}
    rows = []
    for r, raw, st in images:
        for name, params in best_settings.items():
            t0 = time.perf_counter()
            result = FILTERS[name][0](st["gray"], **params)
            rows.append({"filter": name, "ssi": ssi(st["gray"], result, st["sector"]),
                         "mpi": mpi(st["gray"], result, st["sector"]), "ms": (time.perf_counter() - t0) * 1000})
    show(pd.DataFrame(rows).groupby("filter").mean().round(3), "R1 filters on real images (SSI lower = smoother):")

    # ----- R2: point operations, then Lee 7 -----
    ops = {"none": lambda g, s: g, "stretch": lambda g, s: contrast_stretch(g, s),
           "global HE": lambda g, s: global_he(g)}
    for tiles in (4, 8):
        for clip in (1.0, 2.0, 3.0, 4.0, 6.0):
            ops[f"CLAHE {clip:g}/{tiles}x{tiles}"] = (lambda c, t: lambda g, s: clahe_opencv(g, c, t))(clip, tiles)
    rows = []
    for r, raw, st in images:
        regions = fixed_regions(st["gray"], st["sector"])
        for name, op in ops.items():
            final = lee(op(st["gray"], st["sector"]), win=7)
            row = {"op": name, "depth_uneven": depth_unevenness(final, st["sector"]),
                   "ssi": ssi(st["gray"], final, st["sector"])}
            row["cnr"] = cnr(final, *regions) if regions is not None else np.nan
            rows.append(row)
    show(pd.DataFrame(rows).groupby("op", sort=False).mean().round(3), "R2 point operations + Lee 7:")

    # ----- R3: my CLAHE against OpenCV -----
    biggest = 0
    for r, raw, st in images[:10]:          # my CLAHE is slow, 10 images are enough to show it
        for clip, tiles in [(2.0, 8), (3.0, 8), (4.0, 4)]:
            diff = np.abs(clahe_opencv(st["gray"], clip, tiles).astype(int) - clahe_own(st["gray"], clip, tiles).astype(int))
            biggest = max(biggest, int(diff.max()))
    print("\nR3 my CLAHE vs OpenCV, biggest difference:", biggest, "grey levels")

    # ----- R4: does the cyst stay black? HE vs CLAHE -----
    rows = []
    for r, raw, st in images:
        regions = fixed_regions(st["gray"], st["sector"])
        if regions is None:
            continue
        inner, ring = regions
        for name, img in [("none", st["gray"]), ("CLAHE 2/8x8", clahe_opencv(st["gray"], 2.0, 8)),
                          ("global HE", global_he(st["gray"]))]:
            x = lee(img, win=7)
            rows.append({"class": r["class_name"], "op": name, "inside_mean": float(x[inner > 0].mean()),
                         "inside_to_ring": float(x[inner > 0].mean() / max(x[ring > 0].mean(), 1))})
    show(pd.DataFrame(rows).groupby("op", sort=False)[["inside_mean", "inside_to_ring"]].mean().round(3),
         "R4 brightness inside the cysts (HE makes black cysts grey):")

    # figure: the steps on one image of every class
    fig, axes = plt.subplots(5, 4, figsize=(9, 11))
    for number in range(5):
        r, raw, st = next(x for x in images if x[0]["label"] == number)
        after_clahe = clahe_opencv(st["gray"])
        steps = [raw if raw.ndim == 2 else raw[:, :, :3][:, :, ::-1], st["gray"], after_clahe, lee(after_clahe)]
        for k, img in enumerate(steps):
            axes[number, k].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[number, k].axis("off")
        axes[number, 0].set_title(CLASS_NAMES[number], fontsize=9, loc="left")
    for k, t in enumerate(["original", "standardised", "CLAHE", "CLAHE + Lee 7"]):
        axes[0, k].set_title(t if k else "original\n" + CLASS_NAMES[0], fontsize=9)
    fig.tight_layout()
    save_figure(fig, out / "fig_real_pipeline.png")


# =====================================================================================
# PHASE 3  SEGMENTATION
# =====================================================================================
INPUTS = {
    "raw speckle": lambda g: g,
    "CLAHE only": lambda g: clahe_opencv(g, 2.0, 8),
    "Lee 15 only": lambda g: lee(g, win=15),
    "CLAHE -> Lee 7": lambda g: lee(clahe_opencv(g, 2.0, 8), win=7),
    "CLAHE -> Lee 15": lambda g: lee(clahe_opencv(g, 2.0, 8), win=15),
}
MAIN_INPUT = "CLAHE -> Lee 15"


def make_phantom_set(offset):
    # 20 normal phantoms + 20 PCOS phantoms. offset 0 = tune set, offset 1000 = test set
    out = []
    for layout, make in (("standard", make_phantom), ("pcos", make_pcos_phantom)):
        for i in range(20):
            s = SEED + offset + i
            clean, labels, ovary = make(seed=s)
            g = to_u8(add_speckle(clean, 1.0, seed=s))
            inputs = {}
            for name, fn in INPUTS.items():
                inputs[name] = fn(g)
            out.append({"layout": layout, "lab": labels, "roi": phantom_roi(ovary), "inputs": inputs})
    return out


def score_phantom(ph, img, settings):
    o = segment(img, ph["roi"], settings)
    return {"dice": dice(o["labels"], ph["lab"]), **object_scores(o["labels"], ph["lab"])}


def try_settings(phantoms, settings_list, input_name=MAIN_INPUT):
    rows = []
    for number, settings in enumerate(settings_list):
        full = {**SEG_START, **settings}
        for ph in phantoms:
            rows.append({"cfg": number, **settings, "layout": ph["layout"],
                         **score_phantom(ph, ph["inputs"][input_name], full)})
    return pd.DataFrame(rows)


def best_settings(df, keys):
    # best = highest object F1, mean of both layouts (equal weight), then Dice
    table = df.groupby(keys + ["layout"])[["obj_f1", "dice"]].mean().groupby(keys).mean()
    table = table.sort_values(["obj_f1", "dice"], ascending=False)
    top = table.index[0] if len(keys) > 1 else [table.index[0]]
    return dict(zip(keys, top)), table


def phase3_phantom():
    out = OUTPUT / "phase3" / "phantom"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    tune = make_phantom_set(0)
    test = make_phantom_set(1000)
    chosen = {}

    # ----- my erosion / dilation against OpenCV -----
    mask = (tune[0]["inputs"][MAIN_INPUT] < 60).astype(np.uint8) * 255
    for r in (1, 2, 3):
        same_e = np.array_equal(erode_own(mask, r), cv2.erode(mask, disk(r)))
        same_d = np.array_equal(dilate_own(mask, r), cv2.dilate(mask, disk(r)))
        print(f"my erosion / dilation r={r} same as OpenCV: {same_e} / {same_d}")

    # ----- S1: which threshold -----
    rows = []
    for ph in tune:
        img = ph["inputs"][MAIN_INPUT]
        for block in (31, 51, 101):
            for c in (5, 10, 20):
                rows.append({"threshold": f"adaptive b{block} c{c}", "layout": ph["layout"],
                             "dice": dice(threshold_adaptive(img, ph["roi"], block, c), ph["lab"] > 0)})
        for name in ("otsu", "multiotsu"):
            rows.append({"threshold": name, "layout": ph["layout"],
                         "dice": dice(THRESHOLDS[name](img, ph["roi"]), ph["lab"] > 0)})
    s1 = pd.DataFrame(rows).groupby(["threshold", "layout"])["dice"].mean().unstack()
    s1["mean"] = s1.mean(axis=1)
    s1 = s1.sort_values("mean", ascending=False)
    show(s1.round(3).head(5), "S1 threshold only, Dice (tune phantoms):")
    top = s1.index[0]
    if top.startswith("adaptive"):
        _, b, c = top.split()
        chosen.update({"threshold": "adaptive", "block": int(b[1:]), "c": float(c[1:])})
    else:
        chosen["threshold"] = top

    # ----- S2: opening and closing size -----
    grid = []
    for o in (0, 1, 2, 3, 4):
        for c in (0, 1, 2, 3):
            grid.append({**chosen, "open_r": o, "close_r": c})
    best, table = best_settings(try_settings(tune, grid), ["open_r", "close_r"])
    show(table.head(6).round(3), "S2 opening x closing (object F1):")
    chosen.update(best)

    # ----- S3: watershed -----
    grid = [{**chosen, "watershed": "none"}]
    for w in ("distance", "gradient"):
        for h in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            for sm in (0.0, 1.0):
                grid.append({**chosen, "watershed": w, "h": h, "smooth": sm})
    for a in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        grid.append({**chosen, "watershed": "distance", "alpha": a, "smooth": 1.0})
    s3 = try_settings(tune, grid)
    alpha_rows = s3[s3["alpha"].notna()]
    by_alpha = alpha_rows.groupby(["alpha", "layout"])["obj_f1"].mean().unstack()
    by_alpha["mean"] = by_alpha.mean(axis=1)
    show(by_alpha.round(3), "S3 my scale free watershed markers, object F1 for each alpha:")
    allowed = sorted(by_alpha.index[by_alpha["mean"] >= by_alpha["mean"].max() - 0.02])
    print("alpha values the phantom accepts (within 0.02 of the best):", allowed, " my alpha:", SEG_FINAL["alpha"])
    assert SEG_FINAL["alpha"] in allowed
    chosen.update({"watershed": "distance", "alpha": SEG_FINAL["alpha"], "smooth": 1.0})

    # ----- S2b: add one step at a time (TEST phantoms) -----
    off = {"remove_border": False, "min_area": 0}
    steps = [("threshold only", {"open_r": 0, "close_r": 0, "fill": False, "watershed": "none", **off}),
             ("+ opening", {"close_r": 0, "fill": False, "watershed": "none", **off}),
             ("+ hole filling", {"watershed": "none", **off}),
             ("+ watershed", {**off}),
             ("+ border and area rules", {})]
    rows = []
    for name, change in steps:
        settings = {**SEG_START, **chosen, **change}
        for ph in test:
            rows.append({"step": name, "layout": ph["layout"], **score_phantom(ph, ph["inputs"][MAIN_INPUT], settings)})
    s2b = pd.DataFrame(rows).groupby(["step", "layout"], sort=False)[["dice", "obj_f1"]].mean().unstack().round(3)
    show(s2b, "S2b one step at a time (TEST phantoms):")

    # ----- S4: does preprocessing help? every input gets its own best opening and alpha -----
    rows = []
    for name in INPUTS:
        grid = [{**chosen, "open_r": o, "alpha": a} for o in (0, 1, 2, 3, 4) for a in (0.05, 0.1, 0.2, 0.3, 0.4)]
        best, _ = best_settings(try_settings(tune, grid, name), ["open_r", "alpha"])
        settings = {**SEG_START, **chosen, **best}
        for ph in test:
            rows.append({"input": name, "layout": ph["layout"], **score_phantom(ph, ph["inputs"][name], settings)})
    s4 = pd.DataFrame(rows).groupby(["input", "layout"], sort=False)[["obj_f1", "count_err"]].mean().unstack().round(3)
    show(s4, "S4 different inputs, each tuned on its own (TEST phantoms):")

    # ----- S5: Canny edges -----
    rows = []
    for ph in test:
        truth = cv2.bitwise_or(label_borders(ph["lab"]), label_borders((ph["roi"] > 0).astype(np.int32)))
        for name in INPUTS:
            e = canny_auto(ph["inputs"][name], cv2.dilate(ph["roi"], np.ones((15, 15), np.uint8)))
            rows.append({"input": name, **boundary_f1(e, truth, tol=2)})
    show(pd.DataFrame(rows).groupby("input", sort=False).mean().round(3), "S5 Canny edges, boundary F1:")

    # figure: the steps on one PCOS test phantom
    ph = next(p for p in test if p["layout"] == "pcos")
    o = segment(ph["inputs"][MAIN_INPUT], ph["roi"], {**SEG_START, **chosen})
    panels = [("speckle", ph["inputs"]["raw speckle"]), ("CLAHE -> Lee 15", ph["inputs"][MAIN_INPUT]),
              ("threshold", o["mask_stages"]["threshold"]), ("opening", o["mask_stages"]["opened"]),
              ("fill", o["mask_stages"]["filled"]), ("distance map", o["dist"]),
              ("watershed", o["labels"]), ("truth", ph["lab"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.1 * len(panels), 2.5))
    for ax, (t, img) in zip(axes, panels):
        ax.imshow(img, cmap="nipy_spectral" if t in ("watershed", "truth") else "gray")
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, out / "fig_seg_stages_pcos.png")


def phase3_real():
    out = OUTPUT / "phase3" / "real"
    out.mkdir(parents=True, exist_ok=True)
    sample = training_sample()
    rows = []
    for _, r in sample.iterrows():
        raw = read_image(image_path(r["rel_path"]))
        pp = preprocess(raw, lee_window=LEE_WINDOW_SEG)
        for name, img in (("processed", pp["final"]), ("raw", pp["standardized"])):
            labels = segment(img, pp["sector"])["labels"]
            areas = np.bincount(labels.ravel())[1:]
            areas = areas[areas > 0]
            rows.append({"class": r["class_name"], "input": name, "n_objects": len(areas),
                         "largest_area": int(areas.max()) if len(areas) else 0})
    table = pd.DataFrame(rows).groupby(["class", "input"])[["n_objects", "largest_area"]].median().unstack()
    show(table.reindex(CLASS_NAMES), "median per image (raw vs processed input):")


# =====================================================================================
# PHASE 4  FEATURES
# =====================================================================================

def phase4_validation():
    # V1: perfect digital circles. the true circularity is 1
    rows = []
    for r in [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]:
        yy, xx = np.mgrid[0:128, 0:128]
        c = 64 + 0.3
        m = (((yy - c) ** 2 + (xx - c) ** 2) <= r * r).astype(np.uint8)
        rp = regionprops(m)[0]
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        rows.append({"radius": r, "pixel perimeter": circularity(rp.area, rp.perimeter),
                     "Crofton": circularity(rp.area, rp.perimeter_crofton),
                     "contour": circularity(rp.area, cv2.arcLength(contours[0], True))})
    show(pd.DataFrame(rows).round(3), "V1 circularity of perfect circles (should be 1):")

    # V2: features of found objects vs features of the true objects (test phantoms)
    rows = []
    for layout, make in (("standard", make_phantom), ("pcos", make_pcos_phantom)):
        for i in range(20):
            s = SEED + 1000 + i
            clean, truth, ovary = make(seed=s)
            g = to_u8(add_speckle(clean, 1.0, seed=s))
            roi = phantom_roi(ovary)
            found = segment(lee(clahe_opencv(g, 2.0, 8), win=15), roi)["labels"]
            f_found = {o["label"]: o for o in object_features(found, g, roi)}
            f_true = {o["label"]: o for o in object_features(truth, g, roi)}
            for a in f_found:
                pa = found == a
                for b in np.unique(truth[pa]):
                    if b == 0:
                        continue
                    gb = truth == b
                    if (pa & gb).sum() / (pa | gb).sum() >= 0.5:
                        row = {}
                        for k in ("area", "eq_diameter", "circularity", "aspect", "eccentricity", "echo_ratio"):
                            row[k + "_true"] = f_true[b][k]
                            row[k + "_found"] = f_found[a][k]
                        rows.append(row)
    v2 = pd.DataFrame(rows)
    summary = []
    for k in ("area", "eq_diameter", "circularity", "aspect", "eccentricity", "echo_ratio"):
        t = v2[k + "_true"]
        p = v2[k + "_found"]
        if k in ("area", "eq_diameter"):
            error = f"{100 * ((p - t) / t).abs().mean():.1f} %"
        else:
            error = f"+-{(p - t).abs().mean():.3f}"
        summary.append({"feature": k, "error": error, "pearson_r": round(np.corrcoef(t, p)[0, 1], 3)})
    show(pd.DataFrame(summary), f"V2 found vs true objects ({len(v2)} objects):")


def phase4_extract():
    out = OUTPUT / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    data = load_split("all")
    object_rows = []
    image_rows = []
    t0 = time.perf_counter()
    for i, (_, r) in enumerate(data.iterrows()):
        raw = read_image(image_path(r["rel_path"]))
        objects, feats = features_of_image(raw)
        meta = {k: r[k] for k in ("rel_path", "source", "label", "class_name", "group", "group_rep", "split")}
        for o in objects:
            object_rows.append({**meta, **o})
        image_rows.append({**meta, **feats})
        if i % 200 == 0:
            print(f"  features {i} / {len(data)}")
    pd.DataFrame(object_rows).to_csv(out / "features_objects.csv", index=False)
    pd.DataFrame(image_rows).to_csv(out / "features_images.csv", index=False)
    print(f"{len(image_rows)} images, {1000 * (time.perf_counter() - t0) / len(image_rows):.0f} ms per image")


def holm(p):
    # Holm correction: smallest p x m, next p x (m - 1), ... and never going down
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def feature_models():
    return {
        "random forest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1)),
        "logistic regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)),
    }


def phase4_analysis():
    df = pd.read_csv(first_existing(OUTPUT / "phase4" / "features_images.csv",
                                    RESULTS / "phase4" / "features_images.csv"))
    train_all = df[df["split"] == "train"]
    train = train_all[train_all["group_rep"]]           # one image per scan for statistics
    val = df[(df["split"] == "val") & df["group_rep"]]

    # A2: Kruskal Wallis (compares ranks, no normal distribution needed)
    rows = []
    for f in ANATOMY + NUISANCE:
        groups = [train.loc[train["class_name"] == c, f].dropna() for c in CLASS_NAMES]
        groups = [g for g in groups if len(g) > 1]
        H, p = kruskal(*groups)
        n = sum(len(g) for g in groups)
        k = len(groups)
        rows.append({"feature": f, "type": "anatomy" if f in ANATOMY else "nuisance",
                     "epsilon2": (H - k + 1) / (n - k), "p": p})
    a2 = pd.DataFrame(rows).sort_values("epsilon2", ascending=False)
    a2["p_holm"] = holm(a2["p"].to_numpy())
    show(a2.head(8).round(4), "A2 strongest features (epsilon2 = how much the class explains):")

    # A3: pairs of classes, Mann Whitney U + rank biserial r
    rows = []
    for a, b in [("Simple Cyst", "Complex Cyst"), ("PCOS", "Normal"), ("PCOS", "Dominant Follicle")]:
        for f in ANATOMY:
            x = train.loc[train["class_name"] == a, f].dropna()
            y = train.loc[train["class_name"] == b, f].dropna()
            U, p = mannwhitneyu(x, y, alternative="two-sided")
            rows.append({"pair": f"{a} vs {b}", "feature": f, "median_a": x.median(), "median_b": y.median(),
                         "r": 1 - 2 * U / (len(x) * len(y)), "p": p})
    a3 = pd.DataFrame(rows)
    a3["p_holm"] = holm(a3["p"].to_numpy())
    a3["size"] = a3["r"].abs()
    show(a3.sort_values(["pair", "size"], ascending=[True, False]).groupby("pair").head(2).round(3),
         "A3 top 2 features per pair:")

    # A4: classifiers. the NUISANCE set is the "confound probe"
    sets = {"anatomy": ANATOMY, "nuisance (confound probe)": NUISANCE, "both": ANATOMY + NUISANCE}
    y_train = train_all["label"].to_numpy()
    g_train = train_all["group"].to_numpy()
    is_rep = train_all["group_rep"].to_numpy()
    rows = []
    for set_name, columns in sets.items():
        X = train_all[columns].to_numpy(float)
        X_val = val[columns].to_numpy(float)
        for model_name, model in feature_models().items():
            f1s = []
            folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            for tr, te in folds.split(X, y_train, g_train):
                model.fit(X[tr], y_train[tr])
                te = te[is_rep[te]]
                f1s.append(f1_score(y_train[te], model.predict(X[te]), average="macro"))
            model.fit(X, y_train)
            rows.append({"features": set_name, "model": model_name, "cv_macro_f1": np.mean(f1s),
                         "val_macro_f1": f1_score(val["label"], model.predict(X_val), average="macro")})
    show(pd.DataFrame(rows).round(3), "A4 classifiers on features (chance = 0.20):")

    # A5: inside one source only
    rows = []
    for source, names in (("kaggle", ["Simple Cyst", "Complex Cyst"]), ("borna", ["Normal", "PCOS", "Dominant Follicle"])):
        tr = train_all[train_all["class_name"].isin(names)]
        va = val[val["class_name"].isin(names)]
        for set_name, columns in (("anatomy", ANATOMY), ("nuisance", NUISANCE)):
            model = feature_models()["random forest"]
            model.fit(tr[columns].to_numpy(float), tr["label"])
            rows.append({"source": source, "features": set_name, "chance": 1 / len(names),
                         "val_macro_f1": f1_score(va["label"], model.predict(va[columns].to_numpy(float)), average="macro")})
    show(pd.DataFrame(rows).round(3), "A5 inside one source:")


# =====================================================================================
# PHASE 5  CNN
# =====================================================================================

def phase5_cache():
    data = load_split("all")
    for i, (_, r) in enumerate(data.iterrows()):
        missing = [v for v in VARIANTS if not cache_file(v, r["rel_path"]).exists()]
        if not missing:
            continue
        raw = read_image(image_path(r["rel_path"]))
        for v in missing:
            file = cache_file(v, r["rel_path"])
            file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(file), make_input(raw, v)[:, :, ::-1])      # RGB -> BGR
        if i % 100 == 0:
            print(f"  cache {i} / {len(data)}")
    print("all inputs are ready")


def phase5_train(model_names=None, variants=None, seeds=None, max_epochs=None):
    # main inputs first (A_raw, B_pre, B_seg), then the extra tests
    main = ("A_raw", "B_pre", "B_seg")
    queue = []
    for main_first in (True, False):
        for seed in seeds or SEEDS:
            for model_name, s in MODEL_SETTINGS.items():
                if model_names and model_name not in model_names:
                    continue
                for v in s["variants"]:
                    if (v in main) != main_first or (variants and v not in variants):
                        continue
                    queue.append((model_name, v, seed))
    print(len(queue), "runs")
    for model_name, v, seed in queue:
        train_one(model_name, v, seed, max_epochs)


def read_runs(folder):
    runs = []
    for meta_file in sorted(folder.glob("*/meta.json")):
        meta = json.loads(meta_file.read_text())
        test = pd.read_csv(meta_file.parent / "pred_test.csv")
        meta["test"] = test[test["group_rep"]].sort_values("rel_path").reset_index(drop=True)
        runs.append(meta)
    return runs


def inside_source(table, pred):
    # macro F1 inside Kaggle (simple vs complex) and inside Borna (normal / PCOS / DF)
    out = {}
    for source, labels in (("kaggle", [2, 3]), ("borna", [0, 1, 4])):
        keep = table["label"].isin(labels).to_numpy()
        out[source + "_macro_f1"] = scores(table["label"].to_numpy()[keep], pred[keep], labels)["macro_f1"]
    return out


def phase5_evaluate(folder=TRAINED_RUNS):
    """The test set is used here, ONE time, after all training is done."""
    out = OUTPUT / "phase5" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    runs = read_runs(folder)
    print(len(runs), "runs found in", folder)
    labels = range(len(CLASS_NAMES))

    # one row per run
    rows = []
    for r in runs:
        t = r["test"]
        rows.append({"model": r["model"], "variant": r["variant"], "seed": r["seed"],
                     **scores(t["label"].to_numpy(), t["pred"].to_numpy(), labels),
                     **inside_source(t, t["pred"].to_numpy())})
    per_run = pd.DataFrame(rows)
    per_seed = per_run.groupby(["model", "variant"])[["macro_f1", "kaggle_macro_f1", "borna_macro_f1"]].agg(["mean", "std"])
    show(per_seed.round(3), "test macro F1, mean and std over the 3 seeds:")

    # seed ensemble = mean of the 3 probabilities
    ensemble = {}
    rows = []
    y = runs[0]["test"]["label"].to_numpy()
    for (m, v), _ in per_run.groupby(["model", "variant"]):
        group = [r for r in runs if r["model"] == m and r["variant"] == v]
        probs = np.mean([r["test"][[f"p{k}" for k in labels]].to_numpy() for r in group], axis=0)
        ensemble[(m, v)] = probs.argmax(1)
        rows.append({"model": m, "variant": v, **scores(y, ensemble[(m, v)], labels)})
    show(pd.DataFrame(rows).round(3), "seed ensemble:")

    # B against A, on the same scans
    rows = []
    for m in per_run["model"].unique():
        for v in sorted(per_run[per_run["model"] == m]["variant"].unique()):
            if v == "A_raw":
                continue
            rows.append({"model": m, "compare": f"{v} vs A_raw",
                         **bootstrap_difference(y, ensemble[(m, "A_raw")], ensemble[(m, v)]),
                         **mcnemar(y, ensemble[(m, "A_raw")], ensemble[(m, v)])})
    compare = pd.DataFrame(rows)
    compare.round(4).to_csv(out / "comparisons.csv", index=False)
    show(compare.round(3), "B vs A (difference, 95 % interval, McNemar p):")

    # baselines from phase 4 on the same test scans
    feats = pd.read_csv(first_existing(OUTPUT / "phase4" / "features_images.csv",
                                       RESULTS / "phase4" / "features_images.csv"))
    tr = feats[feats["split"] == "train"]
    te = feats[(feats["split"] == "test") & feats["group_rep"]].sort_values("rel_path")
    for name, columns in (("anatomy features", ANATOMY), ("nuisance only", NUISANCE)):
        model = feature_models()["random forest"]
        model.fit(tr[columns].to_numpy(float), tr["label"])
        p = model.predict(te[columns].to_numpy(float))
        print(f"baseline random forest, {name}: macro F1 {scores(te['label'].to_numpy(), p, labels)['macro_f1']:.3f}")

    # figure
    fig, ax = plt.subplots(figsize=(9, 3.8))
    variant_order = [v for v in VARIANTS if v in per_run["variant"].unique()]
    x = np.arange(len(variant_order))
    for j, m in enumerate(["resnet18", "smallcnn"]):
        d = per_run[per_run["model"] == m].groupby("variant")["macro_f1"]
        ax.bar(x + (j - 0.5) * 0.4, d.mean().reindex(variant_order), 0.36, yerr=d.std().reindex(variant_order),
               capsize=2, color=COLORS[j], label=m)
    ax.set_xticks(x, variant_order)
    ax.set_ylabel("test macro F1")
    ax.set_ylim(0, 1)
    ax.legend()
    save_figure(fig, out / "fig_main_results.png")


def phase5_gradcam():
    out = OUTPUT / "phase5" / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    test = test_scans()
    rows = []
    for model_name, s in MODEL_SETTINGS.items():
        for v in s["variants"]:
            if not have_models(model_name, v, seeds=[42]):
                print("skipped, no model file:", model_name, v)
                continue
            model = load_models(model_name, v, seeds=[42])[0]
            cam_maker = GradCAM(model, gradcam_layer(model, model_name))
            data = UltrasoundImages(test, v, train=False)
            geometry = VARIANTS[v].get("geometry", "letterbox")
            for i in range(len(data)):
                x, y, _ = data[i]
                cam, pred = cam_maker(x[None])
                cam = cv2.resize(cam, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
                st = standardize(read_image(image_path(test.loc[i, "rel_path"])), True, geometry)
                regions = {"padding": st["valid"] == 0, "outside_scan": (st["valid"] > 0) & (st["sector"] == 0)}
                if geometry == "letterbox":
                    regions["objects"] = cv2.imread(str(cache_file("B_seg", test.loc[i, "rel_path"])))[:, :, 0] > 127
                total = cam.sum() + 1e-12
                row = {"model": model_name, "variant": v}
                for k, r in regions.items():
                    row[k + "_heat"] = float(cam[r].sum() / total)
                    row[k + "_area"] = float(r.mean())
                rows.append(row)
            print("Grad-CAM done:", model_name, v)
    table = pd.DataFrame(rows).groupby(["model", "variant"]).mean()
    table.round(3).to_csv(out / "gradcam_summary.csv")
    show(table.round(3), "share of the heat map vs share of the image area:")


# =====================================================================================
# PHASE 6  ROBUSTNESS
# =====================================================================================

def phase6_robustness():
    out = OUTPUT / "phase6" / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    test = test_scans()
    y = test["label"].to_numpy()
    raws = [read_image(image_path(p)) for p in test["rel_path"]]
    models = {}
    for model_name in MODEL_SETTINGS:
        for v in ["A_raw", "B_pre", "B_seg"]:
            if have_models(model_name, v):
                models[(model_name, v)] = load_models(model_name, v)
            else:
                print("skipped, no model file:", model_name, v)

    rows = []
    predictions = {}
    for kind, level, value in damage_list():
        t0 = time.perf_counter()
        inputs = {"A_raw": [], "B_pre": [], "B_seg": []}
        for i, raw in enumerate(raws):
            bad = damage(raw, kind, value, seed=i)
            for v in inputs:
                inputs[v].append(to_tensor(make_input(bad, v))[0])
        for (model_name, v), nets in models.items():
            X = torch.stack(inputs[v])
            probs = np.concatenate([predict_mean(nets, X[j:j + 32]) for j in range(0, len(X), 32)])
            predictions[(model_name, v, kind, level)] = probs.argmax(1)
            rows.append({"model": model_name, "variant": v, "condition": kind, "level": level,
                         "macro_f1": scores(y, probs.argmax(1), range(5))["macro_f1"]})
        print(f"{kind:13s} {level:9s} done ({time.perf_counter() - t0:.0f} s)")

    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "robustness.csv", index=False)
    wide = table.pivot_table(index=["condition", "level"], columns=["model", "variant"], values="macro_f1", sort=False)
    show(wide.round(3), "test macro F1 with damaged images:")

    rows = []
    for model_name in MODEL_SETTINGS:
        if (model_name, "A_raw") not in models or (model_name, "B_pre") not in models:
            continue
        for kind, level, _ in damage_list():
            a = predictions[(model_name, "A_raw", kind, level)]
            b = predictions[(model_name, "B_pre", kind, level)]
            rows.append({"model": model_name, "condition": kind, "level": level,
                         **bootstrap_difference(y, a, b), **mcnemar(y, a, b)})
    compare = pd.DataFrame(rows)
    compare.round(4).to_csv(out / "comparisons.csv", index=False)
    show(compare[["model", "condition", "level", "delta_macro_f1", "ci_low", "ci_high", "p_mcnemar"]].round(3),
         "B_pre minus A_raw:")


# =====================================================================================
EXPERIMENTS = {
    "phase1_explore": phase1_explore,
    "phase1_audit": phase1_audit,
    "phase1_split": phase1_split,
    "phase2_phantom": phase2_phantom,
    "phase2_real": phase2_real,
    "phase3_phantom": phase3_phantom,
    "phase3_real": phase3_real,
    "phase4_validation": phase4_validation,
    "phase4_extract": phase4_extract,
    "phase4_analysis": phase4_analysis,
    "phase5_cache": phase5_cache,
    "phase5_train": phase5_train,
    "phase5_evaluate": phase5_evaluate,
    "phase5_gradcam": phase5_gradcam,
    "phase6_robustness": phase6_robustness,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in EXPERIMENTS:
        print(__doc__)
        sys.exit(1)
    start = time.perf_counter()
    if sys.argv[1] == "phase1_explore" and len(sys.argv) > 2:
        phase1_explore(sys.argv[2])                     # "project" or "kaggle_audit"
    elif sys.argv[1] == "phase5_train" and len(sys.argv) > 2:
        phase5_train(model_names=[sys.argv[2]])         # for example: phase5_train smallcnn
    else:
        EXPERIMENTS[sys.argv[1]]()
    print(f"\ndone in {time.perf_counter() - start:.0f} s")
