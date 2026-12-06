"""PHASE 3a - Segmentation study on phantoms with pixel-exact ground truth.

Two phantom layouts x speckle strength 1.0:
  standard   isolated follicles/cysts + one septated cyst            (20 tune + 20 test)
  pcos       ring of small touching follicles ("string of pearls")   (20 tune + 20 test)
Parameters are TUNED on the tune phantoms and REPORTED on separate test phantoms.

Experiments
  S1 threshold method   Otsu vs adaptive (local mean) vs 3-class Otsu
  S2 morphology         opening radius x closing radius; then a step-by-step ablation
  S3 watershed          none / distance / gradient  x  h (marker dynamic)
  S4 input image        raw speckle, CLAHE only, Lee only, CLAHE->Lee7, CLAHE->Lee15.
                        Each input gets ITS OWN best opening radius and h (tuned on the tune
                        set), so preprocessing is not favoured by the tuning.
  S5 edge detection     auto-Canny boundary F1 (tolerance 2 px) for the same inputs
Outputs: outputs/phase3/phantom/
    .venv\\Scripts\\python scripts\\phase3_phantom_study.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import load_config  # noqa: E402
from ovarian.preprocessing.phantom import add_speckle, make_pcos_phantom, make_phantom, to_u8  # noqa: E402
from ovarian.preprocessing.point_ops import clahe_cv  # noqa: E402
from ovarian.preprocessing.speckle_filters import lee  # noqa: E402
from ovarian.segmentation import metrics as SM  # noqa: E402
from ovarian.segmentation.edges import canny_auto  # noqa: E402
from ovarian.segmentation.pipeline import DEFAULTS, phantom_roi, segment  # noqa: E402
from ovarian.utils import set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

N = 20
INPUTS = {
    "raw speckle": lambda g: g,
    "CLAHE only": lambda g: clahe_cv(g, 2.0, 8),
    "Lee 15 only": lambda g: lee(g, win=15),
    "CLAHE -> Lee 7": lambda g: lee(clahe_cv(g, 2.0, 8), win=7),
    "CLAHE -> Lee 15": lambda g: lee(clahe_cv(g, 2.0, 8), win=15),
}
MAIN_INPUT = "CLAHE -> Lee 15"


def make_set(offset: int, seed: int):
    out = []
    for layout, mk in (("standard", make_phantom), ("pcos", make_pcos_phantom)):
        for i in range(N):
            s = seed + offset + i
            f, lab, ov = mk(seed=s)
            g = to_u8(add_speckle(f, 1.0, seed=s))
            out.append({"layout": layout, "i": i, "clean": to_u8(f), "lab": lab, "roi": phantom_roi(ov),
                        "inputs": {k: fn(g) for k, fn in INPUTS.items()}})
    return out


def evaluate(ph, img, params) -> dict:
    o = segment(img, ph["roi"], params)
    return {"dice": SM.dice(o["labels"], ph["lab"]), **SM.object_metrics(o["labels"], ph["lab"])}


def run_grid(phs, grid: list[dict], input_name: str = MAIN_INPUT) -> pd.DataFrame:
    rows = []
    for gi, p in enumerate(grid):
        prm = {**DEFAULTS, **p}
        for ph in phs:
            rows.append({"cfg": gi, **p, "layout": ph["layout"], **evaluate(ph, ph["inputs"][input_name], prm)})
    return pd.DataFrame(rows)


def best_of(df: pd.DataFrame, keys: list[str]) -> dict:
    """Best configuration = highest object F1 averaged over BOTH layouts (equal weight),
    tie-break by pixel Dice."""
    s = df.groupby(keys + ["layout"])[["obj_f1", "dice"]].mean().groupby(keys).mean()
    s = s.sort_values(["obj_f1", "dice"], ascending=False)
    return dict(zip(keys, s.index[0] if len(keys) > 1 else [s.index[0]])), s


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase3" / "phantom"
    out.mkdir(parents=True, exist_ok=True)
    tune, test = make_set(0, cfg["seed"]), make_set(1000, cfg["seed"])
    chosen = {}

    # ---------------------------------------------------------------- S1 threshold method
    from ovarian.segmentation import threshold as T
    rows = []
    for block, c in itertools.product((31, 51, 101), (5, 10, 20)):
        for ph in tune:
            img = ph["inputs"][MAIN_INPUT]
            m = T.adaptive(img, ph["roi"], block, c)
            rows.append({"threshold": f"adaptive b{block} c{c}", "layout": ph["layout"],
                         "dice_threshold_only": SM.dice(m, ph["lab"] > 0)})
    for name in ("otsu", "multiotsu"):
        for ph in tune:
            m = T.METHODS[name](ph["inputs"][MAIN_INPUT], ph["roi"])
            rows.append({"threshold": name, "layout": ph["layout"], "dice_threshold_only": SM.dice(m, ph["lab"] > 0)})
    s1b = pd.DataFrame(rows).groupby(["threshold", "layout"])["dice_threshold_only"].mean().unstack().round(4)
    s1b["mean"] = s1b.mean(axis=1)
    s1b = s1b.sort_values("mean", ascending=False)
    s1b.to_csv(out / "s1_threshold_methods.csv")
    print("S1 - raw threshold masks (before morphology), pixel Dice on tune phantoms:\n", s1b.round(3).to_string())
    top = s1b.index[0]
    if top.startswith("adaptive"):
        _, b, c = top.split()
        chosen.update({"threshold": "adaptive", "block": int(b[1:]), "c": float(c[1:])})
    else:
        chosen["threshold"] = top

    # ---------------------------------------------------------------- S2 morphology radii
    grid = [{**chosen, "open_r": o, "close_r": c} for o in (0, 1, 2, 3, 4) for c in (0, 1, 2, 3)]
    s2 = run_grid(tune, grid)
    b2, s2s = best_of(s2, ["open_r", "close_r"])
    s2s.round(4).to_csv(out / "s2_morphology_grid.csv")
    print("\nS2 - opening x closing radius (object F1 / Dice, mean of both layouts), top 8:\n",
          s2s.head(8).round(3).to_string())
    chosen.update(b2)

    # ---------------------------------------------------------------- S3 watershed
    # absolute marker dynamic h (pixels) and scale-relative dynamic alpha (fraction of the
    # component's largest inscribed radius). On phantoms (perfect circles) a tiny absolute h is
    # best; on real training images it cut irregular cysts into pieces, so the RELATIVE rule is
    # used in the pipeline and alpha is tuned here (docs/phase3_segmentation.md).
    alphas = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
    grid = ([{**chosen, "watershed": "none"}] +
            [{**chosen, "watershed": w, "h": h, "smooth": sm} for w in ("distance", "gradient")
             for h in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0) for sm in (0.0, 1.0)] +
            [{**chosen, "watershed": "distance", "alpha": a, "smooth": 1.0} for a in alphas])
    s3 = run_grid(tune, grid)

    def ws_name(r):
        if r["watershed"] == "none":
            return "none"
        if "alpha" in r and pd.notna(r["alpha"]):
            return f"{r['watershed']} alpha={r['alpha']} s={r['smooth']}"
        return f"{r['watershed']} h={r['h']} s={r['smooth']}"

    s3["ws_cfg"] = s3.apply(ws_name, axis=1)
    s3s = (s3.groupby(["ws_cfg", "layout"])[["obj_f1", "dice", "merges", "splits", "count_err"]].mean()
           .unstack("layout").round(3))
    s3s[("obj_f1", "mean")] = s3s["obj_f1"].mean(axis=1)
    s3s = s3s.sort_values(("obj_f1", "mean"), ascending=False)
    s3s.to_csv(out / "s3_watershed.csv")
    print("\nS3 - watershed (tune phantoms), top 12:\n", s3s.head(12).to_string())
    rel = s3s[s3s.index.str.contains("alpha=")]
    print("\nS3 - relative rule only:\n", rel.to_string())
    # Phantom follicles are perfect circles, so splitting always pays and the phantom optimum sits at
    # the smallest alpha; real irregular cysts were then cut into pieces. Rule: take the LARGEST alpha
    # whose mean object F1 is within 0.02 of the best (most robust setting the phantom still accepts).
    # The phantom only gives the ADMISSIBLE range; the final value inside it was chosen on real
    # training images (0.05 cut irregular cysts into pieces, 0.15 lost 2 genuine large cysts of
    # 100 images) and is read from the config. The assertion keeps config and evidence consistent.
    rel_f1 = pd.Series({float(i.split()[1].split("=")[1]): v for i, v in rel[("obj_f1", "mean")].items()})
    admissible = sorted(rel_f1[rel_f1 >= rel_f1.max() - 0.02].index)
    cfg_alpha = float(cfg["segmentation"]["alpha"])
    print(f"alpha admissible by the 0.02 tolerance rule: {admissible}; config alpha = {cfg_alpha}")
    assert cfg_alpha in admissible, "config alpha is outside the range accepted by the phantom study"
    chosen.update({"watershed": "distance", "alpha": cfg_alpha, "smooth": 1.0})

    # step-by-step ablation with the chosen parameters
    # (same order as the pipeline: mask-level steps, watershed, then per-object filters)
    off = {"remove_border": False, "min_area": 0}
    steps = [("threshold only", {"open_r": 0, "close_r": 0, "fill": False, "watershed": "none", **off}),
             ("+ opening", {"close_r": 0, "fill": False, "watershed": "none", **off}),
             ("+ closing", {"fill": False, "watershed": "none", **off}),
             ("+ hole filling", {"watershed": "none", **off}),
             ("+ watershed", {**off}),
             ("+ border rule", {"min_area": 0}),
             ("+ area filter", {})]
    rows = []
    for name, override in steps:
        prm = {**DEFAULTS, **chosen, **override}
        for ph in test:
            rows.append({"step": name, "layout": ph["layout"], **evaluate(ph, ph["inputs"][MAIN_INPUT], prm)})
    abl = (pd.DataFrame(rows).groupby(["step", "layout"], sort=False)[["dice", "obj_f1", "n_pred", "merges"]]
           .mean().unstack("layout").round(3))
    abl.to_csv(out / "s2b_pipeline_ablation_test.csv")
    print("\nS2b - step-by-step ablation (TEST phantoms):\n", abl.to_string())

    # ---------------------------------------------------------------- S4 input image (core hypothesis)
    per_input = {}
    tune_grid = [{"open_r": o, "alpha": a} for o in (0, 1, 2, 3, 4) for a in (0.05, 0.1, 0.2, 0.3, 0.4)]
    rows = []
    for name in INPUTS:
        g = run_grid(tune, [{**chosen, **p} for p in tune_grid], input_name=name)
        bp, _ = best_of(g, ["open_r", "alpha"])
        per_input[name] = {**chosen, **bp}
        for ph in test:
            rows.append({"input": name, "layout": ph["layout"], **bp,
                         **evaluate(ph, ph["inputs"][name], {**DEFAULTS, **per_input[name]})})
    s4 = pd.DataFrame(rows)
    s4s = (s4.groupby(["input", "layout"], sort=False)[["dice", "obj_f1", "obj_precision", "obj_recall", "count_err"]]
           .agg(["mean", "std"]).round(3))
    s4s.to_csv(out / "s4_input_comparison_test.csv")
    print("\nS4 - input image, each with its own tuned open_r / alpha (TEST phantoms):\n",
          s4.groupby(["input", "layout"], sort=False)[["dice", "obj_f1", "count_err"]].mean().unstack().round(3).to_string())
    print("per-input tuned parameters:", {k: {"open_r": v["open_r"], "alpha": v["alpha"]} for k, v in per_input.items()})

    # ---------------------------------------------------------------- S5 edges
    rows = []
    for ph in test:
        ref = SM.label_boundaries(ph["lab"])                       # true follicle / cyst walls
        ref = cv2.bitwise_or(ref, SM.label_boundaries((ph["roi"] > 0).astype(np.int32)))   # + ovary outline
        for name in INPUTS:
            e = canny_auto(ph["inputs"][name], cv2.dilate(ph["roi"], np.ones((15, 15), np.uint8)))
            rows.append({"input": name, "layout": ph["layout"], **SM.boundary_f1(e, ref, tol=2)})
    s5 = pd.DataFrame(rows).groupby("input", sort=False)[["b_precision", "b_recall", "b_f1"]].mean().round(3)
    s5.to_csv(out / "s5_edges_test.csv")
    print("\nS5 - auto-Canny boundary F1 vs true walls (tolerance 2 px, TEST phantoms):\n", s5.to_string())

    chosen = {k: (v.item() if hasattr(v, "item") else v) for k, v in chosen.items()}   # numpy -> python
    (out / "chosen_parameters.json").write_text(json.dumps(chosen, indent=2))
    print("\nChosen segmentation parameters:", chosen)

    # ---------------------------------------------------------------- figures
    prm = {**DEFAULTS, **chosen}
    ph = next(p for p in test if p["layout"] == "pcos")
    img = ph["inputs"][MAIN_INPUT]
    o = segment(img, ph["roi"], prm)
    st = o["mask_stages"]

    def colour(lab):
        rng = np.random.default_rng(3)
        lut = (rng.uniform(0.25, 1.0, (int(lab.max()) + 1, 3)) * 255).astype(np.uint8)
        lut[0] = 0
        return lut[lab]

    panels = [("Speckled input", ph["inputs"]["raw speckle"], "gray"), ("CLAHE -> Lee 15", img, "gray"),
              (f"{prm['threshold']} (dark class)", st["threshold"], "gray"), (f"Opening r={prm['open_r']}", st["opened"], "gray"),
              (f"Closing r={prm['close_r']} + fill", st["filled"], "gray"), ("Watershed + object filters", st["final"], "gray"),
              ("Distance map + markers", None, None), (f"Watershed ({prm['watershed']})", colour(o["labels"]), None),
              ("Ground truth", colour(ph["lab"]), None)]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.05 * len(panels), 2.6))
    for ax, (t, im, cm) in zip(axes, panels):
        if t.startswith("Distance"):
            ax.imshow(o["dist"] if o["dist"] is not None else np.zeros_like(img), cmap="magma")
            if o["markers"] is not None:
                ys, xs = np.nonzero(o["markers"])
                ax.scatter(xs, ys, s=4, c=viz.CLASS_COLORS[2])
        else:
            ax.imshow(im, cmap=cm)
        ax.set_title(t, fontsize=7.5)
        ax.axis("off")
    om = SM.object_metrics(o["labels"], ph["lab"])
    fig.suptitle(f"Segmentation stages on a PCOS phantom (test set): {om['n_pred']} objects found, "
                 f"{om['n_true']} true; object F1 {om['obj_f1']:.2f}", fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_seg_stages_pcos.png")

    # watershed h sweep
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, layout in zip(axes, ("standard", "pcos")):
        d = s3[s3["layout"] == layout]
        none = d[d["watershed"] == "none"]["obj_f1"].mean()
        ax.axhline(none, color=viz.TEXT_2, lw=1, ls="--")
        ax.annotate("no watershed", (3.0, none), xytext=(-4, 4), textcoords="offset points", ha="right",
                    fontsize=8, color=viz.TEXT_2)
        for j, (w, sm) in enumerate([("distance", 1.0), ("distance", 0.0), ("gradient", 1.0)]):
            dd = d[(d["watershed"] == w) & (d["smooth"] == sm)].groupby("h")["obj_f1"].mean()
            ax.plot(dd.index, dd.values, marker="o", ms=4, lw=2, color=viz.CLASS_COLORS[j],
                    label=f"{w}, smooth {sm:g}")
        ax.set_title(f"{layout} phantoms"); ax.set_xlabel("marker dynamic h (pixels)")
    axes[0].set_ylabel("Object F1 (IoU >= 0.5)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    viz.save(fig, out / "fig_watershed_sweep.png")

    # relative rule: object F1 vs alpha, both layouts
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    rel_rows = s3[s3["ws_cfg"].str.contains("alpha=")]
    for j, layout in enumerate(("standard", "pcos")):
        dd = rel_rows[rel_rows["layout"] == layout].groupby("alpha")["obj_f1"].mean()
        ax.plot(dd.index, dd.values, marker="o", ms=4, lw=2, color=viz.CLASS_COLORS[j], label=f"{layout} phantoms")
    ax.axvline(chosen["alpha"], color=viz.TEXT_2, lw=1, ls=":")
    ax.set_xlabel("alpha  (split if neck <= (1 - alpha) x object radius)")
    ax.set_ylabel("Object F1 (IoU >= 0.5)")
    ax.set_title("Scale-relative watershed markers (tune phantoms)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    viz.save(fig, out / "fig_watershed_alpha.png")

    # input comparison
    order = list(INPUTS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, met, t in zip(axes, ["dice", "obj_f1"], ["Pixel Dice", "Object F1"]):
        for j, layout in enumerate(("standard", "pcos")):
            d = s4[s4["layout"] == layout].groupby("input", sort=False)[met]
            m, sd = d.mean().reindex(order), d.std().reindex(order)
            ax.bar(np.arange(len(order)) + (j - 0.5) * 0.38, m, 0.36, yerr=sd, capsize=2, label=layout,
                   color=viz.CLASS_COLORS[j], edgecolor="white", error_kw={"elinewidth": 0.8, "ecolor": viz.TEXT_2})
        ax.set_xticks(range(len(order)), order, rotation=20, fontsize=8)
        ax.set_title(t); ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Same segmentation pipeline, different input images (each tuned separately; test phantoms)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_input_comparison.png")

    # edges
    ph = next(p for p in test if p["layout"] == "standard")
    fig, axes = plt.subplots(2, len(INPUTS), figsize=(2.2 * len(INPUTS), 4.6))
    for k, name in enumerate(INPUTS):
        im = ph["inputs"][name]
        axes[0, k].imshow(im, cmap="gray"); axes[0, k].set_title(name, fontsize=8)
        axes[1, k].imshow(canny_auto(im, cv2.dilate(ph["roi"], np.ones((15, 15), np.uint8))), cmap="gray")
        axes[1, k].set_title(f"boundary F1 {s5.loc[name, 'b_f1']:.2f}", fontsize=8)
        for r in range(2):
            axes[r, k].axis("off")
    fig.suptitle("Auto-Canny edges: speckle produces false edges; preprocessing leaves the real walls",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_edges.png")


if __name__ == "__main__":
    main()
