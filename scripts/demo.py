"""LIVE DEMO - one ultrasound image through the whole project pipeline.

    input -> standardise (grey, inpaint overlays, letterbox, sector mask)
          -> CLAHE -> Lee speckle filter                     (Phase 2)
          -> 3-class Otsu -> opening -> hole filling -> watershed -> object filters  (Phase 3)
          -> geometric features of the detected structures                            (Phase 4)
          -> CNN prediction on the RAW input (Experiment A) and on the PREPROCESSED input
             (Experiment B), each the mean of the 3 seeds, + Grad-CAM heat maps        (Phase 5)
Optionally the input is first degraded (speckle, blur, low contrast, illumination, low
resolution) to show a challenging case.

    .venv\\Scripts\\python scripts\\demo.py --random                 # random TEST scan
    .venv\\Scripts\\python scripts\\demo.py --test 12                # test scan no. 12 (0-93)
    .venv\\Scripts\\python scripts\\demo.py --image path\\to\\scan.png
    .venv\\Scripts\\python scripts\\demo.py --test 12 --perturb speckle --level severe
    .venv\\Scripts\\python scripts\\demo.py --list                   # list the test scans
    .venv\\Scripts\\python scripts\\demo.py --scores                 # accuracy / F1 on all 94 test scans
Add --model smallcnn for the own CNN, --no-show to only save the figure (outputs/demo/).
Only TEST scans (never seen in training) should be used to show predictions.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.features.geometry import image_features, object_features  # noqa: E402
from ovarian.models.evaluate import GradCAM  # noqa: E402
from ovarian.models.infer import load_ensemble, predict_proba, to_tensor, variant_input  # noqa: E402
from ovarian.models.nets import gradcam_target  # noqa: E402
from ovarian.preprocessing.perturb import LEVELS, perturb  # noqa: E402
from ovarian.preprocessing.pipeline import params_from_config, preprocess  # noqa: E402
from ovarian.segmentation.pipeline import segment  # noqa: E402
from ovarian.utils import imread_any  # noqa: E402
from ovarian.viz import plt  # noqa: E402

VARIANTS = ("A_raw", "B_pre")


def pick_image(cfg, args) -> tuple[Path, dict | None]:
    """Return (file path, metadata row or None)."""
    all_df = pd.read_csv(cfg["paths"]["splits"] / "all.csv")
    test = all_df[(all_df["split"] == "test") & all_df["group_rep"]].sort_values("rel_path").reset_index(drop=True)
    if args.list:
        print(test[["rel_path", "class_name"]].to_string())
        sys.exit(0)
    if args.image:
        p = Path(args.image)
        hit = all_df[all_df["rel_path"].str.split("/").str[-1] == p.name]
        row = hit.iloc[0].to_dict() if len(hit) == 1 else None
        if row is not None and row["split"] != "test":
            print(f"WARNING: this image is in the {row['split'].upper()} split - the networks have "
                  "seen it (or a copy of it) during training, so its prediction proves nothing.")
        return p, row
    i = np.random.default_rng().integers(len(test)) if args.random else args.test
    row = test.iloc[int(i)].to_dict()
    print(f"test scan {int(i)}: {row['rel_path']}  (true class: {row['class_name']})")
    return image_path(cfg, row["rel_path"]), row


def print_scores(cfg) -> None:
    """Overall success on the 94 held-out test scans (saved by Phase 5 and Phase 6, nothing is retrained)."""
    out = cfg["paths"]["outputs"]
    ens = pd.read_csv(out / "phase5" / "eval" / "ensemble.csv")
    ens = ens[ens["variant"].isin(VARIANTS)].set_index(["model", "variant"])
    n = 94
    print(f"\nTEST RESULTS on {n} scans never used in training (mean of 3 seeds per network)\n")
    print(f"{'model':10s} {'input':16s} {'accuracy':>16s} {'balanced acc.':>14s} {'macro-F1':>9s}"
          f" {'Kaggle cysts F1':>16s} {'Borna F1':>9s}")
    for (model, v), r in ens.iterrows():
        right = int(round(r["accuracy"] * n))
        name = "raw (A)" if v == "A_raw" else "preprocessed (B)"
        print(f"{model:10s} {name:16s} {100 * r['accuracy']:6.1f} % ({right:2d}/{n})"
              f" {100 * r['balanced_accuracy']:12.1f} % {r['macro_f1']:9.3f} {r['kaggle_macro_f1']:16.3f}"
              f" {r['borna_macro_f1']:9.3f}")
    base = pd.read_csv(out / "phase5" / "eval" / "baselines.csv").iloc[0]
    print(f"{'baseline':10s} {'RF on features':16s} {100 * base['accuracy']:6.1f} % "
          f"({int(round(base['accuracy'] * n)):2d}/{n}) {100 * base['balanced_accuracy']:12.1f} %"
          f" {base['macro_f1']:9.3f}")
    print("\nMacro-F1 is the main score: Normal has only 5 test scans, so plain accuracy hides its errors.")

    rob = pd.read_csv(out / "phase6" / "robustness" / "robustness.csv")
    rob = rob[(rob["condition"] != "none") & rob["variant"].isin(VARIANTS)]
    print(f"\nROBUSTNESS: the same test scans damaged on purpose ({rob['condition'].nunique()} kinds x 2 levels)")
    for model, d in rob.groupby("model"):
        piv = d.pivot_table(index=["condition", "level"], columns="variant", values="macro_f1")
        wins = int((piv["B_pre"] > piv["A_raw"]).sum())
        print(f"  {model:9s} mean macro-F1  raw (A) {piv['A_raw'].mean():.3f}   preprocessed (B) "
              f"{piv['B_pre'].mean():.3f}   B better in {wins}/{len(piv)} conditions")


def overlay_labels(gray: np.ndarray, labels: np.ndarray) -> np.ndarray:
    rgb = np.dstack([gray] * 3).astype(np.float32) / 255
    rng = np.random.default_rng(1)
    for lab in range(1, labels.max() + 1):
        m = labels == lab
        if m.any():
            rgb[m] = 0.45 * rgb[m] + 0.55 * rng.uniform(0.3, 1.0, 3)
    for lab in range(1, labels.max() + 1):
        cs, _ = cv2.findContours((labels == lab).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (1.0, 1.0, 0.2), 1)
    return np.clip(rgb, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--image")
    g.add_argument("--test", type=int, default=0)
    g.add_argument("--random", action="store_true")
    g.add_argument("--list", action="store_true")
    g.add_argument("--scores", action="store_true", help="print accuracy and F1 on all 94 test scans")
    ap.add_argument("--perturb", default="none", choices=["none", *LEVELS])
    ap.add_argument("--level", default="severe", choices=["moderate", "severe"])
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "smallcnn"])
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    if args.scores:
        print_scores(cfg)
        return
    viz.apply_style()
    names = cfg["class_names"]
    path, row = pick_image(cfg, args)
    timing = {}

    t = time.perf_counter()
    raw = imread_any(path)
    if raw is None:
        sys.exit(f"cannot read {path}")
    if args.perturb != "none":
        raw = perturb(raw, args.perturb, LEVELS[args.perturb][args.level], seed=0)
    timing["read (+ degrade)"] = time.perf_counter() - t

    # Phase 2: preprocessing (CNN parameters: CLAHE 2.0 / 8x8, Lee 7x7)
    t = time.perf_counter()
    pp = preprocess(raw, params_from_config(cfg))
    timing["preprocess (CLAHE + Lee 7)"] = time.perf_counter() - t

    # Phase 3: segmentation (on the stronger Lee 15x15 smoothing used for segmentation)
    t = time.perf_counter()
    ps = preprocess(raw, params_from_config(cfg, for_segmentation=True))
    seg = segment(ps["final"], ps["sector"], cfg["segmentation"])
    timing["segment (Otsu + morphology + watershed)"] = time.perf_counter() - t

    # Phase 4: features
    t = time.perf_counter()
    objs = object_features(seg["labels"], ps["standardized"], ps["sector"])
    feats = image_features(objs, ps["sector"], ps["valid"], ps["standardized"], raw.shape[:2])
    timing["features"] = time.perf_counter() - t

    # Phase 5: CNN, experiment A vs B, seed ensembles + Grad-CAM of seed 42
    probs, cams, inputs = {}, {}, {}
    for v in VARIANTS:
        t = time.perf_counter()
        inputs[v] = variant_input(raw, cfg, v)
        x = to_tensor(inputs[v], cfg["phase5"]["image_size"])
        nets = load_ensemble(cfg, args.model, v)
        probs[v] = predict_proba(nets, x)[0]
        cam_net = load_ensemble(cfg, args.model, v, seeds=[cfg["phase5"]["seeds"][0]])[0]
        cam, _ = GradCAM(cam_net, gradcam_target(cam_net, args.model))(x)
        cams[v] = cv2.resize(cam, inputs[v].shape[1::-1], interpolation=cv2.INTER_LINEAR)
        timing[f"CNN {v} (3 seeds + Grad-CAM)"] = time.perf_counter() - t

    # ---------------- console summary ----------------
    true = row["class_name"] if row else "unknown"
    print(f"\ntrue class: {true}")
    for v in VARIANTS:
        k = int(np.argmax(probs[v]))
        print(f"  {args.model} {v:6s}: {names[k]:18s} p = {probs[v][k]:.2f}   "
              + "  ".join(f"{n[:6]} {p:.2f}" for n, p in zip(names, probs[v])))
    print(f"segmented structures: {feats['n_objects']} (follicle-sized: {feats['n_small']})")
    print("timing: " + ", ".join(f"{k} {1000 * s:.0f} ms" for k, s in timing.items()))

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.8])
    raw_show = raw if raw.ndim == 2 else cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    panels = [
        (raw_show, f"(a) input{' + ' + args.perturb + ' (' + args.level + ')' if args.perturb != 'none' else ''}\n"
                   f"{raw.shape[1]}x{raw.shape[0]} px"),
        (pp["standardized"], "(b) standardised: grey, overlays inpainted,\nletterbox 256x256"),
        (pp["intermediate"], "(c) CLAHE (clip 2.0, 8x8 tiles)"),
        (pp["final"], "(d) + Lee 7x7, outside sector = 0\n= Experiment B input"),
        (seg["mask_stages"]["filled"], "(e) 3-class Otsu -> opening r=3\n-> hole filling (Lee 15x15 input)"),
        (overlay_labels(ps["standardized"], seg["labels"]),
         f"(f) watershed + filters: {feats['n_objects']} structures"),
    ]
    for j, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[j // 4, j % 4])
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255 if img.dtype == np.uint8 and img.ndim == 2 else None)
        ax.set_title(title, fontsize=9); ax.axis("off")
    for j, v in enumerate(VARIANTS):
        ax = fig.add_subplot(gs[1, 2 + j])
        ax.imshow(inputs[v][:, :, 0], cmap="gray", vmin=0, vmax=255)
        ax.imshow(cams[v], cmap="jet", alpha=0.4, vmin=0, vmax=1)
        k = int(np.argmax(probs[v]))
        ax.set_title(f"({'gh'[j]}) Grad-CAM {args.model} {v}\n-> {names[k]} ({probs[v][k]:.2f})", fontsize=9)
        ax.axis("off")

    ax = fig.add_subplot(gs[2, :2])
    y = np.arange(len(names)); h = 0.38
    for j, v in enumerate(VARIANTS):
        ax.barh(y + (j - 0.5) * h, probs[v], h * 0.95, color=viz.CLASS_COLORS[j],
                label=f"{v} ({'raw' if v == 'A_raw' else 'preprocessed'})")
    ax.set_yticks(y, [f"{n}{'  <- true' if n == true else ''}" for n in names], fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("probability (mean of 3 seeds)")
    ax.legend(fontsize=8, loc="lower right"); ax.set_title("(i) CNN prediction, Experiment A vs B", fontsize=10)

    ax = fig.add_subplot(gs[2, 2:]); ax.axis("off")
    big = max(objs, key=lambda o: o["area"]) if objs else None
    lines = [f"true class: {true}" + (f"   (split: {row['split']})" if row else ""),
             f"structures: {feats['n_objects']}   follicle-sized (rel. diameter < 0.10): {feats['n_small']}",
             f"dark area / sector: {feats['dark_area_frac']:.3f}"]
    if big:
        lines += [f"largest: rel. diameter {big['rel_diameter']:.3f}, circularity {big['circularity']:.2f}, "
                  f"solidity {big['solidity']:.2f}",
                  f"         echo ratio {big['echo_ratio']:.2f}, internal CV {big['internal_cv']:.2f}"]
    lines += ["", "time per stage:"] + [f"  {k}: {1000 * s:.0f} ms" for k, s in timing.items()]
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
    ax.set_title("(j) geometric features (Phase 4) and run time", fontsize=10, loc="left")

    fig.suptitle(f"{path.name}", fontweight="bold")
    fig.tight_layout()
    out = cfg["paths"]["outputs"] / "demo"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.perturb}_{args.level}" if args.perturb != "none" else ""
    fig.savefig(out / f"{path.stem}_{args.model}{tag}.png", dpi=110)
    print(f"figure saved: {out / (path.stem + '_' + args.model + tag + '.png')}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
