"""PHASE 6a - Challenging cases: are preprocessed-input CNNs more robust to degraded scans?

Every test representative (94 scans) is degraded with 5 acquisition problems x 2 severities
(src/ovarian/preprocessing/perturb.py; levels fixed BEFORE running) plus the clean scan.
The degraded RAW image then goes through each variant's normal pipeline, and the trained
seed ensembles of Phase 5 (no retraining) predict it.

Question: does Experiment B (CLAHE + Lee, + segmentation mask) lose LESS macro-F1 than
Experiment A (raw) when the input is degraded?  Intuition: CLAHE should undo low contrast
and depth attenuation and the Lee filter should absorb extra speckle, so B could be more
stable even though it was not more accurate on clean scans.

Checks: the "clean" condition must reproduce the Phase 5 ensemble predictions exactly.
Outputs: outputs/phase6/robustness/
    .venv\\Scripts\\python scripts\\phase6_robustness.py        (~10 min on CPU)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.models.evaluate import bootstrap_diff, mcnemar, metrics  # noqa: E402
from ovarian.models.infer import load_ensemble, predict_proba, to_tensor, variant_input  # noqa: E402
from ovarian.preprocessing.perturb import conditions, perturb  # noqa: E402
from ovarian.utils import imread_any, set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

MODELS = {"resnet18": ["A_raw", "B_pre", "B_seg"], "smallcnn": ["A_raw", "B_pre", "B_seg"]}
SHORT = {"none": "clean", "speckle": "speckle", "blur": "blur", "low_contrast": "low contr.",
         "illumination": "illum.", "low_res": "low res."}


def plot_summary(summ: pd.DataFrame, out: Path) -> None:
    conds = [(c, lv) for c, lv, _ in conditions()]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.2), sharey=True)
    for ax, m in zip(axes, MODELS):
        x = np.arange(len(conds)); w = 0.27
        for j, v in enumerate(MODELS[m]):
            s = summ[(summ.model == m) & (summ.variant == v)].set_index(["condition", "level"]).loc[conds]
            ax.bar(x + (j - 1) * w, s["macro_f1"], w * 0.92, color=viz.CLASS_COLORS[j], label=v)
        ax.set_xticks(x, ["clean" if c == "none" else f"{SHORT[c]}\n{lv[:3]}." for c, lv in conds], fontsize=9)
        ax.set_title(f"{m}: test macro-F1 under degraded inputs (seed ensemble, 94 scans)", fontsize=10.5)
        ax.set_ylim(0, 1); ax.grid(axis="x", visible=False); ax.set_ylabel("macro-F1")
    axes[0].legend(fontsize=9, ncol=3, loc="upper right")
    fig.tight_layout()
    viz.save(fig, out / "fig_robustness.png")


def main() -> None:
    cfg = load_config()
    if "--figures-only" in sys.argv:          # redraw from the saved CSV, no inference
        viz.apply_style()
        out = cfg["paths"]["outputs"] / "phase6" / "robustness"
        plot_summary(pd.read_csv(out / "robustness.csv"), out)
        return
    set_seed(cfg["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    viz.apply_style()
    names = cfg["class_names"]
    out = cfg["paths"]["outputs"] / "phase6" / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(cfg["paths"]["splits"] / "test.csv")
    test = test[test["group_rep"]].sort_values("rel_path").reset_index(drop=True)
    y = test["label"].to_numpy()
    raws = [imread_any(image_path(cfg, p)) for p in test["rel_path"]]
    variants = sorted({v for vs in MODELS.values() for v in vs})
    nets = {(m, v): load_ensemble(cfg, m, v) for m, vs in MODELS.items() for v in vs}
    size = cfg["phase5"]["image_size"]

    rows, examples = [], {}
    for kind, level, value in conditions():
        t0 = time.perf_counter()
        xs = {v: [] for v in variants}
        for i, raw in enumerate(raws):
            deg = perturb(raw, kind, value, seed=i)
            for v in variants:
                inp = variant_input(deg, cfg, v)
                xs[v].append(to_tensor(inp, size)[0])
                if i == 0 and v in ("A_raw", "B_pre"):
                    examples[(kind, level, v)] = inp[:, :, 0] if v == "A_raw" else inp[:, :, 1]
        for (m, v), ens in nets.items():
            X = torch.stack(xs[v])
            P = np.concatenate([predict_proba(ens, X[j:j + 32]) for j in range(0, len(X), 32)])
            d = test[["rel_path", "source", "label"]].copy()
            d["model"], d["variant"], d["condition"], d["level"] = m, v, kind, level
            d["pred"] = P.argmax(1)
            for k in range(P.shape[1]):
                d[f"p{k}"] = P[:, k]
            rows.append(d)
        print(f"{kind:13s} {level:9s} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(out / "predictions.csv", index=False)

    # --- sanity check: clean condition == Phase 5 seed ensemble
    for (m, v) in nets:
        runs = [pd.read_csv(cfg["paths"]["outputs"] / "phase5" / "runs" / f"{m}_{v}_s{s}" / "pred_test.csv")
                .set_index("rel_path").loc[test["rel_path"], [f"p{k}" for k in range(len(names))]].to_numpy()
                for s in cfg["phase5"]["seeds"]]
        clean = pred[(pred.model == m) & (pred.variant == v) & (pred.condition == "none")]
        diff = np.abs(np.mean(runs, 0) - clean[[f"p{k}" for k in range(len(names))]].to_numpy()).max()
        assert diff < 1e-4, f"{m} {v}: clean predictions differ from Phase 5 by {diff}"
    print("sanity check passed: clean condition reproduces the Phase 5 ensembles")

    # --- metrics per condition
    labels = list(range(len(names)))
    summ = []
    for (m, v, c, lv), g in pred.groupby(["model", "variant", "condition", "level"], sort=False):
        r = metrics(g["label"].to_numpy(), g["pred"].to_numpy(), labels)
        summ.append({"model": m, "variant": v, "condition": c, "level": lv, **r})
    summ = pd.DataFrame(summ)
    clean_f1 = summ[summ.condition == "none"].set_index(["model", "variant"])["macro_f1"]
    summ["drop_vs_clean"] = summ.apply(lambda r: r["macro_f1"] - clean_f1[(r["model"], r["variant"])], axis=1)
    summ.round(4).to_csv(out / "robustness.csv", index=False)

    # --- B vs A under each condition (paired on the same degraded scans)
    comp = []
    for m, vs in MODELS.items():
        for v in vs[1:]:
            for (c, lv), _ in pred[pred.model == m].groupby(["condition", "level"], sort=False):
                pa = pred[(pred.model == m) & (pred.variant == "A_raw") & (pred.condition == c) & (pred.level == lv)]
                pb = pred[(pred.model == m) & (pred.variant == v) & (pred.condition == c) & (pred.level == lv)]
                b = bootstrap_diff(y, pa["pred"].to_numpy(), pb["pred"].to_numpy(), len(names))
                comp.append({"model": m, "comparison": f"{v} vs A_raw", "condition": c, "level": lv, **b,
                             **mcnemar(y, pa["pred"].to_numpy(), pb["pred"].to_numpy())})
    comp = pd.DataFrame(comp)
    comp.round(4).to_csv(out / "comparisons.csv", index=False)

    piv = summ.pivot_table(index=["condition", "level"], columns=["model", "variant"], values="macro_f1", sort=False)
    print("\nTest macro-F1 (seed ensemble) under each degradation:\n", piv.round(3).to_string())
    print("\nB vs A_raw (delta macro-F1, 95% bootstrap CI, McNemar p):")
    print(comp[["model", "comparison", "condition", "level", "delta_macro_f1", "ci_low", "ci_high", "p_mcnemar"]]
          .round(3).to_string(index=False))

    # --- figure 1: macro-F1 per condition
    plot_summary(summ, out)
    conds = [(c, lv) for c, lv, _ in conditions()]

    # --- figure 2: what the degradations look like (first test scan), A input vs B input
    fig, axes = plt.subplots(2, len(conds), figsize=(1.6 * len(conds), 3.6))
    for j, (c, lv) in enumerate(conds):
        for i, v in enumerate(("A_raw", "B_pre")):
            ax = axes[i, j]
            ax.imshow(examples[(c, lv, v)], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if i == 0:
                ax.set_title("clean" if c == "none" else f"{c}\n{lv}", fontsize=7)
            if j == 0:
                ax.set_ylabel(v, fontsize=8)
    fig.suptitle(f"Degradations of test scan {test.loc[0, 'rel_path']}: raw input (top) vs preprocessed input (bottom)",
                 fontsize=9)
    fig.tight_layout()
    viz.save(fig, out / "fig_perturb_examples.png")


if __name__ == "__main__":
    main()
