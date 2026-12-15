r"""
OVARIAN ULTRASOUND PROJECT - step by step demo for the presentation

Run it from the project folder. Each step shows one part of the project on one TEST scan
(test scans were never used for training, so the result is fair).

    .venv\Scripts\python simple_version\demo.py list              the 94 test scans and their class
    .venv\Scripts\python simple_version\demo.py data              PART 1: copies in Kaggle, my split
    .venv\Scripts\python simple_version\demo.py prepare --test 30 PART 2: grey, marks, letterbox, scan area
    .venv\Scripts\python simple_version\demo.py clahe --test 30   PART 2: histogram equalisation vs CLAHE
    .venv\Scripts\python simple_version\demo.py lee --test 30     PART 2: the Lee speckle filter
    .venv\Scripts\python simple_version\demo.py segment --test 30 PART 3: threshold, opening, watershed
    .venv\Scripts\python simple_version\demo.py features --test 30  PART 4: size and shape numbers
    .venv\Scripts\python simple_version\demo.py cnn --test 30     PART 5: raw (A) vs preprocessed (B) + Grad-CAM
    .venv\Scripts\python simple_version\demo.py robust --test 30 --damage low_contrast --level severe
                                                                PART 6: damaged image, A vs B
    .venv\Scripts\python simple_version\demo.py all --test 30     everything in one figure
    .venv\Scripts\python simple_version\demo.py scores            accuracy and F1 on all 94 test scans

Extra options: --model smallcnn (my own network), --no-show (only save the figure)
The figures are saved in outputs/simple_version/demo/
"""
import argparse
import sys
import time
import warnings

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from ovarian_project import *

# hide a long warning about my old graphics card driver (all runs use the CPU)
warnings.filterwarnings("ignore", message="CUDA initialization")


def finish(fig, name, args):
    file = OUTPUT / "demo" / f"{name}_test{args.test}.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(file, dpi=110)
    print("figure saved:", file)
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


def pick_scan(args):
    test = test_scans()
    row = test.iloc[args.test]
    raw = read_image(image_path(row["rel_path"]))
    print(f"test scan {args.test}: {row['rel_path']}   true class: {row['class_name']}")
    print(f"size {raw.shape[1]} x {raw.shape[0]} px")
    return row, raw


def as_rgb(raw):
    if raw.ndim == 2:
        return raw
    return cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)


def color_labels(gray, labels):
    # grey image with every object in a random colour and a yellow border
    rgb = np.dstack([gray] * 3).astype(np.float32) / 255
    rng = np.random.default_rng(1)
    for k in range(1, labels.max() + 1):
        m = labels == k
        if m.any():
            rgb[m] = 0.45 * rgb[m] + 0.55 * rng.uniform(0.3, 1.0, 3)
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, contours, -1, (1.0, 1.0, 0.2), 1)
    return np.clip(rgb, 0, 1)


def draw(axes, images):
    for ax, (title, img) in zip(np.ravel(axes), images):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")


# ------------------------------------------------------------------------------------
def step_list(args):
    test = test_scans()
    for i, r in test.iterrows():
        print(f"{i:3d}  {r['class_name']:18s} {r['rel_path']}")


def step_data(args):
    # 1. the same Kaggle PCOS scan saved twice, moved and zoomed
    a_file = KAGGLE_FOLDER / "poly_cyst" / "poly_cyst_0001.jpg"
    b_file = KAGGLE_FOLDER / "poly_cyst" / "poly_cyst_0005.jpg"
    ha = image_hashes(a_file)
    hb = image_hashes(b_file)
    bits = int(min((ha[t] != hb[0]).sum() for t in range(8)))
    fa = orb_three_versions(a_file)
    fb = orb_three_versions(b_file)
    inliers = max(ransac_inliers(fa[0], v) for v in fb)
    print(f"\npHash: {bits} of 256 bits are different   (copy limit {PHASH_MAX_BITS}) -> looks different")
    print(f"ORB + RANSAC: {inliers} inliers           (copy limit {ORB_MIN_INLIERS}) -> it is the SAME scan")

    # 2. my split: no group is in two parts
    all_images = load_split("all")
    check_no_leakage(all_images)
    print("\nno copy group is in two parts (checked)")
    table = all_images.pivot_table(index="class_name", columns="split", values="rel_path", aggfunc="count")
    groups = all_images.pivot_table(index="class_name", columns="split", values="group", aggfunc="nunique")
    print("\nimages per class and split:")
    print(table.reindex(CLASS_NAMES)[["train", "val", "test"]].to_string())
    print("\nscan groups per class and split:")
    print(groups.reindex(CLASS_NAMES)[["train", "val", "test"]].to_string())

    # figure: the matching points
    a = cv2.resize(read_image(a_file, cv2.IMREAD_GRAYSCALE), (256, 256), interpolation=cv2.INTER_AREA)
    b = cv2.resize(read_image(b_file, cv2.IMREAD_GRAYSCALE), (256, 256), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=800, fastThreshold=10)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    good = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    _, mask = cv2.estimateAffinePartial2D(np.float32([ka[m.queryIdx].pt for m in good]),
                                          np.float32([kb[m.trainIdx].pt for m in good]),
                                          method=cv2.RANSAC, ransacReprojThreshold=4)
    kept = [m for m, k in zip(good, mask.ravel()) if k]
    picture = cv2.drawMatches(a, ka, b, kb, kept[:60], None, matchColor=(52, 104, 235),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(picture[:, :, ::-1])
    ax.set_title(f"poly_cyst_0001 vs poly_cyst_0005: pHash {bits} bits apart, but {inliers} ORB inliers = same scan")
    ax.axis("off")
    finish(fig, "data", args)


def step_prepare(args):
    row, raw = pick_scan(args)
    gray = to_gray(raw)
    marks = color_marks(raw)
    clean, used_marks = remove_color_marks(raw)
    st = standardize(raw)
    print(f"coloured mark pixels: {100 * (marks > 0).mean():.2f} %  "
          f"({'removed by inpainting' if used_marks.any() else 'not removed (none, or more than 2 % = colour tint)'})")
    print(f"black bars (padding): {100 * (st['valid'] == 0).mean():.1f} % of the 256 x 256 image")
    print(f"scan area: {100 * (st['sector'] > 0).mean():.1f} % of the image")
    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    draw(axes, [("1. original", as_rgb(raw)), ("2. grey", gray), ("3. coloured marks", marks),
                ("4. inpainted + letterbox 256", st["gray"]), ("5. scan area mask", st["sector"])])
    finish(fig, "prepare", args)


def step_clahe(args):
    row, raw = pick_scan(args)
    g = standardize(raw)["gray"]
    sector = standardize(raw)["sector"]
    he = global_he(g)
    cl = clahe_opencv(g)
    t0 = time.perf_counter()
    mine = clahe_own(g)
    print(f"my CLAHE took {time.perf_counter() - t0:.2f} s, biggest difference to OpenCV: "
          f"{int(np.abs(mine.astype(int) - cl.astype(int)).max())} grey levels")
    print(f"clip limit = int(2.0 * 32 * 32 / 256) = {int(CLAHE_CLIP * 32 * 32 / 256)} counts per bin "
          f"(the average bin has 4, so the slope is at most about 2)")
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    images = [("standardised", g), ("global HE", he), ("CLAHE OpenCV", cl), ("CLAHE my code", mine)]
    for k, (t, img) in enumerate(images):
        axes[0, k].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, k].set_title(t)
        axes[0, k].axis("off")
        axes[1, k].hist(img[sector > 0], bins=64, range=(0, 255), color=COLORS[k % 5])
        axes[1, k].set_xlabel("grey value inside the scan")
    finish(fig, "clahe", args)


def step_lee(args):
    row, raw = pick_scan(args)
    pp = preprocess(raw)
    after_clahe = pp["intermediate"]
    W = lee_weight_map(after_clahe)
    print(f"speckle level Cu^2 of this image: {speckle_level(after_clahe.astype(np.float32) / 255):.3f}")
    print(f"mean W: {W[pp['sector'] > 0].mean():.2f}  (0 = smooth, 1 = keep the pixel)")
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    draw(axes, [("after CLAHE", after_clahe),
                ("Lee weight W (bright = edge kept)", W),
                ("Lee 7x7 (CNN input)", pp["final"]),
                ("Lee 15x15 (for segmentation)", preprocess(raw, lee_window=LEE_WINDOW_SEG)["final"]),
                ("Gaussian blur (for comparison)", gaussian(after_clahe, 2.5))])
    finish(fig, "lee", args)


def step_segment(args):
    row, raw = pick_scan(args)
    pp = preprocess(raw, lee_window=LEE_WINDOW_SEG)
    seg = segment(pp["final"], pp["sector"])
    st = seg["mask_stages"]
    n_before = len(np.unique(seg["labels_before_filter"])) - 1
    n_after = len(np.unique(seg["labels"])) - 1
    print(f"objects after the watershed: {n_before},  after the border and area rules: {n_after}")
    dist = seg["dist"] if seg["dist"] is not None else np.zeros_like(pp["final"], np.float32)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    draw(axes, [("input: CLAHE + Lee 15", pp["final"]), ("1. 3 class Otsu, darkest class", st["threshold"]),
                ("2. opening (disk r = 3)", st["opened"]), ("3. holes filled", st["filled"]),
                ("4. distance map", dist),
                ("5. watershed", color_labels(pp["standardized"], seg["labels_before_filter"])),
                ("6. border + area rules", color_labels(pp["standardized"], seg["labels"])),
                ("Canny edges (only to look)", seg["edges"])])
    if seg["markers"] is not None:
        ys, xs = np.nonzero(seg["markers"])
        axes[1, 0].scatter(xs, ys, s=8, c="lime")
        axes[1, 0].set_title("4. distance map + markers (green)", fontsize=9)
    finish(fig, "segment", args)


def step_features(args):
    row, raw = pick_scan(args)
    objects, feats = features_of_image(raw)
    print(f"\n{len(objects)} objects")
    print(f"{'#':>3} {'area':>7} {'rel.diam':>9} {'circular':>9} {'solidity':>9} {'echo':>6}")
    for o in sorted(objects, key=lambda o: -o["area"]):
        print(f"{o['label']:3d} {o['area']:7.0f} {o['rel_diameter']:9.3f} {o['circularity']:9.2f} "
              f"{o['solidity']:9.2f} {o['echo_ratio']:6.2f}")
    print(f"\nfollicle sized objects (rel. diameter < 0.10): {feats['n_small']}")
    print(f"dark area / scan area: {feats['dark_area_frac']:.3f}")
    pp = preprocess(raw, lee_window=LEE_WINDOW_SEG)
    labels = segment(pp["final"], pp["sector"])["labels"]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(color_labels(pp["standardized"], labels))
    for o in objects:
        ax.text(o["cx"], o["cy"], str(o["label"]), color="white", fontsize=9, ha="center", va="center")
    ax.set_title(f"{row['class_name']}: {len(objects)} objects")
    ax.axis("off")
    finish(fig, "features", args)


def predict_a_and_b(raw, model_name):
    out = {}
    for v in ("A_raw", "B_pre"):
        img = make_input(raw, v)
        x = to_tensor(img)
        probs = predict_mean(load_models(model_name, v), x)[0]
        cam_model = load_models(model_name, v, seeds=[42])[0]
        cam, _ = GradCAM(cam_model, gradcam_layer(cam_model, model_name))(x)
        out[v] = (img, probs, cv2.resize(cam, (SIZE, SIZE)))
        best = int(np.argmax(probs))
        print(f"  {v}: {CLASS_NAMES[best]:18s} p = {probs[best]:.2f}   "
              + "  ".join(f"{n[:6]} {p:.2f}" for n, p in zip(CLASS_NAMES, probs)))
    return out


def plot_a_and_b(fig, axes, result, true_class, model_name):
    for k, v in enumerate(("A_raw", "B_pre")):
        img, probs, cam = result[v]
        best = int(np.argmax(probs))
        axes[k].imshow(img[:, :, 0], cmap="gray")
        axes[k].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        axes[k].set_title(f"{v}: {CLASS_NAMES[best]} ({probs[best]:.2f})")
        axes[k].axis("off")
    y = np.arange(5)
    for k, v in enumerate(("A_raw", "B_pre")):
        axes[2].barh(y + (k - 0.5) * 0.38, result[v][1], 0.36, color=COLORS[k], label=v)
    axes[2].set_yticks(y, [n + ("  <- true" if n == true_class else "") for n in CLASS_NAMES])
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 1)
    axes[2].set_xlabel(f"probability (mean of 3 {model_name} networks)")
    axes[2].legend()


def step_cnn(args):
    row, raw = pick_scan(args)
    print(f"\n{args.model}, mean of the 3 seeds:")
    result = predict_a_and_b(raw, args.model)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    plot_a_and_b(fig, axes, result, row["class_name"], args.model)
    finish(fig, "cnn", args)


def step_robust(args):
    row, raw = pick_scan(args)
    value = DAMAGE_LEVELS[args.damage][args.level]
    bad = damage(raw, args.damage, value, seed=0)
    print(f"\nclean image, {args.model}:")
    clean = predict_a_and_b(raw, args.model)
    print(f"\n{args.damage} ({args.level}, value {value}), {args.model}:")
    result = predict_a_and_b(bad, args.model)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    draw(axes[0], [("clean original", as_rgb(raw)), (f"damaged: {args.damage} {args.level}", as_rgb(bad)),
                   ("B input after CLAHE + Lee", result["B_pre"][0][:, :, 0])])
    plot_a_and_b(fig, axes[1], result, row["class_name"], args.model)
    finish(fig, "robust", args)


def step_all(args):
    row, raw = pick_scan(args)
    if args.damage != "none":
        raw = damage(raw, args.damage, DAMAGE_LEVELS[args.damage][args.level], seed=0)
    pp = preprocess(raw)
    ps = preprocess(raw, lee_window=LEE_WINDOW_SEG)
    seg = segment(ps["final"], ps["sector"])
    objects, feats = features_of_image(raw)
    print(f"objects: {feats['n_objects']}  follicle sized: {feats['n_small']}")
    result = predict_a_and_b(raw, args.model)
    fig = plt.figure(figsize=(16, 10))
    images = [("input", as_rgb(raw)), ("standardised", pp["standardized"]), ("CLAHE", pp["intermediate"]),
              ("+ Lee 7 = B input", pp["final"]), ("segmentation mask", seg["mask_stages"]["filled"]),
              ("objects", color_labels(ps["standardized"], seg["labels"]))]
    for k, (t, img) in enumerate(images):
        ax = fig.add_subplot(3, 4, k + 1)
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    axes = [fig.add_subplot(3, 4, 7), fig.add_subplot(3, 4, 8), fig.add_subplot(3, 2, 5)]
    plot_a_and_b(fig, axes, result, row["class_name"], args.model)
    finish(fig, "all", args)


def step_scores(args):
    # the final numbers on the 94 test scans, read from the saved results (nothing is trained again)
    n = 94
    table = pd.read_csv(PROJECT / "outputs" / "phase5" / "eval" / "ensemble.csv")
    table = table[table["variant"].isin(["A_raw", "B_pre"])]
    print(f"\nRESULTS on the {n} test scans (mean of the 3 networks):\n")
    print(f"{'network':10s} {'input':18s} {'accuracy':>16s} {'macro-F1':>9s}")
    for _, r in table.iterrows():
        right = round(r["accuracy"] * n)
        text = "raw (A)" if r["variant"] == "A_raw" else "preprocessed (B)"
        print(f"{r['model']:10s} {text:18s} {100 * r['accuracy']:6.1f} % ({right}/{n}) {r['macro_f1']:9.3f}")
    rf = pd.read_csv(PROJECT / "outputs" / "phase5" / "eval" / "baselines.csv").iloc[0]
    print(f"{'forest':10s} {'size/shape numbers':18s} {100 * rf['accuracy']:6.1f} % "
          f"({round(rf['accuracy'] * n)}/{n}) {rf['macro_f1']:9.3f}")
    print("\nmacro-F1 = mean F1 of the 5 classes. It is my main score, because Normal has only 5 test scans.")

    damaged = pd.read_csv(PROJECT / "outputs" / "phase6" / "robustness" / "robustness.csv")
    damaged = damaged[(damaged["model"] == "resnet18") & (damaged["condition"] != "none")]
    a = damaged[damaged["variant"] == "A_raw"]["macro_f1"].to_numpy()
    b = damaged[damaged["variant"] == "B_pre"]["macro_f1"].to_numpy()
    print(f"\ndamaged test scans (10 kinds), ResNet-18 mean macro-F1: raw {a.mean():.3f}, "
          f"preprocessed {b.mean():.3f}, preprocessed better in {(b > a).sum()} of {len(a)}")


STEPS = {"list": step_list, "data": step_data, "prepare": step_prepare, "clahe": step_clahe,
         "lee": step_lee, "segment": step_segment, "features": step_features, "cnn": step_cnn,
         "robust": step_robust, "all": step_all, "scores": step_scores}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("--test", type=int, default=30, help="number of the test scan (0 to 93)")
    parser.add_argument("--damage", default="none", choices=["none", *DAMAGE_LEVELS])
    parser.add_argument("--level", default="severe", choices=["moderate", "severe"])
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "smallcnn"])
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.step == "robust" and args.damage == "none":
        args.damage = "low_contrast"
    STEPS[args.step](args)
