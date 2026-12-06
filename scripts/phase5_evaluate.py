"""PHASE 5c - Evaluate all finished runs (works on partial results too).

Reads outputs/phase5/runs/*/pred_{val,test}.csv and writes outputs/phase5/eval/:
  runs.csv                one row per run: val + test metrics on group representatives
  summary.csv             mean +- sd over seeds per (model, variant)
  ensemble.csv            seed-ensemble (mean probability) metrics, incl. within-source
  per_class_ensemble.csv  precision / recall / F1 per class
  comparisons.csv         every B variant vs A_raw: seed-paired deltas, McNemar, bootstrap CI
  baselines.csv           Phase 4 feature classifiers on the SAME test images
  figures: fig_main_results, fig_training_curves, fig_confusion, fig_within_source
The test set is used here for the first and only time; nothing is tuned on it.
    .venv\\Scripts\\python scripts\\phase5_evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import load_config  # noqa: E402
from ovarian.features.geometry import ANATOMICAL, NUISANCE  # noqa: E402
from ovarian.models.evaluate import bootstrap_diff, mcnemar, metrics, per_class  # noqa: E402
from ovarian.utils import set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

SOURCES = {"kaggle": [2, 3], "borna": [0, 1, 4]}          # label ids per source


def load_runs(root: Path) -> list[dict]:
    runs = []
    for meta_f in sorted(root.glob("*/meta.json")):
        meta = json.loads(meta_f.read_text())
        meta["dir"] = meta_f.parent
        meta["val"] = pd.read_csv(meta_f.parent / "pred_val.csv")
        t = pd.read_csv(meta_f.parent / "pred_test.csv")
        meta["test"] = t[t["group_rep"]].sort_values("rel_path").reset_index(drop=True)
        runs.append(meta)
    return runs


def within_source(df: pd.DataFrame, pred: np.ndarray) -> dict:
    out = {}
    for src, labs in SOURCES.items():
        m = df["label"].isin(labs).to_numpy()
        y, p = df["label"].to_numpy()[m], pred[m]
        r = metrics(y, p, labels=labs)
        out[f"{src}_acc"], out[f"{src}_macro_f1"] = r["accuracy"], r["macro_f1"]
        # predictions that leave the source (e.g. a Simple Cyst called PCOS) are errors here
        out[f"{src}_cross_source_errors"] = float((~np.isin(p, labs)).mean())
    return out


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    names = cfg["class_names"]
    n_cls = len(names)
    root = cfg["paths"]["outputs"] / "phase5"
    out = root / "eval"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root / "runs")
    print(f"{len(runs)} finished runs")
    if not runs:
        return

    # ---------------------------------------------------------------- per run
    rows = []
    for r in runs:
        t, v = r["test"], r["val"]
        row = {"model": r["model"], "variant": r["variant"], "seed": r["seed"], "best_epoch": r["best_epoch"],
               "epochs_run": r["epochs_run"], "minutes": r["minutes"]}
        row.update({f"val_{k}": x for k, x in metrics(v["label"].to_numpy(), v["pred"].to_numpy(), range(n_cls)).items()})
        row.update({f"test_{k}": x for k, x in metrics(t["label"].to_numpy(), t["pred"].to_numpy(), range(n_cls)).items()})
        row.update({f"test_{k}": x for k, x in within_source(t, t["pred"].to_numpy()).items()})
        rows.append(row)
    rdf = pd.DataFrame(rows)
    rdf.round(4).to_csv(out / "runs.csv", index=False)
    keys = ["model", "variant"]
    cols = ["val_macro_f1", "test_accuracy", "test_balanced_accuracy", "test_macro_f1", "test_weighted_f1",
            "test_kaggle_macro_f1", "test_borna_macro_f1", "test_borna_acc"]
    summ = rdf.groupby(keys)[cols].agg(["mean", "std"])
    summ["n_seeds"] = rdf.groupby(keys).size()
    summ.round(4).to_csv(out / "summary.csv")
    show = rdf.groupby(keys)[["test_macro_f1", "test_accuracy", "test_kaggle_macro_f1", "test_borna_macro_f1"]].agg(
        lambda s: f"{s.mean():.3f}+-{s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}")
    show["seeds"] = rdf.groupby(keys).size()
    print("\nTest set (94 group representatives), mean +- sd over seeds:\n", show.to_string())

    # ---------------------------------------------------------------- ensembles
    ens, pc_rows, ens_pred = [], [], {}
    for (m, v), grp in rdf.groupby(keys):
        rs = [r for r in runs if r["model"] == m and r["variant"] == v]
        t0 = rs[0]["test"]
        assert all((r["test"]["rel_path"] == t0["rel_path"]).all() for r in rs)
        prob = np.mean([r["test"][[f"p{k}" for k in range(n_cls)]].to_numpy() for r in rs], axis=0)
        pred, y = prob.argmax(1), t0["label"].to_numpy()
        ens_pred[(m, v)] = pred
        ens.append({"model": m, "variant": v, "n_seeds": len(rs), **metrics(y, pred, range(n_cls)),
                    **within_source(t0, pred)})
        pc = per_class(y, pred, n_cls)
        for k in range(n_cls):
            pc_rows.append({"model": m, "variant": v, "class": names[k],
                            **{s: float(pc[s][k]) for s in ("precision", "recall", "f1", "support")}})
    ens_df = pd.DataFrame(ens)
    ens_df.round(4).to_csv(out / "ensemble.csv", index=False)
    pd.DataFrame(pc_rows).round(4).to_csv(out / "per_class_ensemble.csv", index=False)
    y_test = runs[0]["test"]["label"].to_numpy()

    # ---------------------------------------------------------------- comparisons vs A_raw
    comp = []
    for m in rdf["model"].unique():
        if (m, "A_raw") not in ens_pred:
            continue
        a_seed = rdf[(rdf["model"] == m) & (rdf["variant"] == "A_raw")].set_index("seed")["test_macro_f1"]
        for v in sorted(rdf[rdf["model"] == m]["variant"].unique()):
            if v == "A_raw":
                continue
            b_seed = rdf[(rdf["model"] == m) & (rdf["variant"] == v)].set_index("seed")["test_macro_f1"]
            common = a_seed.index.intersection(b_seed.index)
            d = (b_seed[common] - a_seed[common])
            comp.append({"model": m, "comparison": f"{v} vs A_raw", "seeds": len(common),
                         "seed_delta_mean": d.mean(), "seed_delta_sd": d.std() if len(d) > 1 else np.nan,
                         "seeds_B_better": int((d > 0).sum()),
                         **bootstrap_diff(y_test, ens_pred[(m, "A_raw")], ens_pred[(m, v)], n_cls),
                         **mcnemar(y_test, ens_pred[(m, "A_raw")], ens_pred[(m, v)])})
    comp_df = pd.DataFrame(comp)
    comp_df.round(4).to_csv(out / "comparisons.csv", index=False)
    if len(comp_df):
        print("\nB variants vs A_raw (test macro-F1; ensemble bootstrap CI, McNemar):\n",
              comp_df[["model", "comparison", "seeds", "seed_delta_mean", "seeds_B_better", "delta_macro_f1",
                       "ci_low", "ci_high", "p_mcnemar"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- Phase 4 baselines, same test images
    from phase4_analysis import models as feature_models
    feats = pd.read_csv(cfg["paths"]["outputs"] / "phase4" / "features_images.csv")
    tr = feats[feats["split"] == "train"]
    te = feats[(feats["split"] == "test") & feats["group_rep"]].sort_values("rel_path")
    assert (te["rel_path"].to_numpy() == runs[0]["test"]["rel_path"].to_numpy()).all()
    base = []
    for set_name, fcols in (("anatomical features", ANATOMICAL), ("acquisition-only (confound probe)", NUISANCE)):
        mdl = feature_models(cfg["seed"])["random forest"]
        mdl.fit(tr[fcols].to_numpy(float), tr["label"])
        p = mdl.predict(te[fcols].to_numpy(float))
        base.append({"baseline": f"RF, {set_name}", **metrics(te["label"].to_numpy(), p, range(n_cls)),
                     **within_source(te.reset_index(drop=True), p)})
    base_df = pd.DataFrame(base)
    base_df.round(4).to_csv(out / "baselines.csv", index=False)
    print("\nPhase 4 baselines on the same test images:\n",
          base_df[["baseline", "accuracy", "macro_f1", "kaggle_macro_f1", "borna_macro_f1"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- figures
    variants = [v for v in cfg["phase5"]["variants"] if v in rdf["variant"].unique()]
    models_ = [m for m in cfg["phase5"]["models"] if m in rdf["model"].unique()]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(variants))
    w = 0.8 / max(len(models_), 1)
    for j, m in enumerate(models_):
        d = rdf[rdf["model"] == m].groupby("variant")["test_macro_f1"]
        mu, sd = d.mean().reindex(variants), d.std().reindex(variants)
        ax.bar(x + (j - (len(models_) - 1) / 2) * w, mu, w * 0.9, yerr=sd, capsize=2, color=viz.CLASS_COLORS[j],
               label=m, edgecolor="white", error_kw={"elinewidth": 0.8, "ecolor": viz.TEXT_2})
    for k, (_, b) in enumerate(base_df.iterrows()):
        ax.axhline(b["macro_f1"], color=viz.TEXT_2, lw=1, ls=["--", ":"][k], label=f"Phase 4 {b['baseline']}")
    ax.set_xticks(x, variants); ax.set_ylabel("Test macro-F1 (mean ± sd over seeds)"); ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, loc="upper center", ncol=4, frameon=False); ax.grid(axis="x", visible=False)
    ax.set_title("Experiment A (raw) vs. B (preprocessed) and ablations - 5 classes, 94 test scans")
    fig.tight_layout()
    viz.save(fig, out / "fig_main_results.png")

    # within-source
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for ax, (src, t) in zip(axes, (("kaggle", "Kaggle: Simple vs Complex cyst"),
                                   ("borna", "Borna: Normal / PCOS / Dominant Follicle"))):
        for j, m in enumerate(models_):
            d = rdf[rdf["model"] == m].groupby("variant")[f"test_{src}_macro_f1"]
            mu, sd = d.mean().reindex(variants), d.std().reindex(variants)
            ax.bar(x + (j - (len(models_) - 1) / 2) * w, mu, w * 0.9, yerr=sd, capsize=2, color=viz.CLASS_COLORS[j],
                   label=m, edgecolor="white", error_kw={"elinewidth": 0.8, "ecolor": viz.TEXT_2})
        for k, (_, b) in enumerate(base_df.iterrows()):
            ax.axhline(b[f"{src}_macro_f1"], color=viz.TEXT_2, lw=1, ls=["--", ":"][k],
                       label=f"Phase 4 {b['baseline']}")
        ax.set_xticks(x, variants, rotation=20, fontsize=8); ax.set_title(t); ax.set_ylim(0, 1.25)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Within-source macro-F1"); axes[0].legend(fontsize=7, loc="upper left", ncol=2, frameon=False)
    fig.suptitle("Within-source performance (dashed: anatomical-feature RF, dotted: acquisition-only RF)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    viz.save(fig, out / "fig_within_source.png")

    # training curves of seed 42 (or first available)
    fig, axes = plt.subplots(len(models_), 2, figsize=(10, 3.1 * len(models_)), squeeze=False)
    for i, m in enumerate(models_):
        for j, v in enumerate([v for v in ("A_raw", "B_pre", "B_seg") if v in variants]):
            rs = sorted([r for r in runs if r["model"] == m and r["variant"] == v], key=lambda r: r["seed"])
            if not rs:
                continue
            h = pd.read_csv(rs[0]["dir"] / "history.csv")
            c = viz.CLASS_COLORS[j]
            axes[i, 0].plot(h["epoch"], h["train_loss"], color=c, lw=1.5, ls="--")
            axes[i, 0].plot(h["epoch"], h["val_loss"], color=c, lw=2, label=f"{v} (val solid, train dashed)")
            axes[i, 1].plot(h["epoch"], h["val_macro_f1"], color=c, lw=2, marker="o", ms=3, label=v)
            axes[i, 1].axvline(rs[0]["best_epoch"], color=c, lw=0.8, ls=":")
        axes[i, 0].set_title(f"{m}: loss (seed {rs[0]['seed']})"); axes[i, 1].set_title(f"{m}: validation macro-F1")
        axes[i, 0].set_xlabel("epoch"); axes[i, 1].set_xlabel("epoch (dotted: selected checkpoint)")
        axes[i, 0].legend(fontsize=7); axes[i, 1].legend(fontsize=7)
    fig.tight_layout()
    viz.save(fig, out / "fig_training_curves.png")

    # confusion matrices of the seed ensembles, A_raw vs B_pre
    pairs = [(m, v) for m in models_ for v in ("A_raw", "B_pre") if (m, v) in ens_pred]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.3 * len(pairs), 4.2), squeeze=False)
    for ax, (m, v) in zip(axes[0], pairs):
        cm = confusion_matrix(y_test, ens_pred[(m, v)], labels=range(n_cls))
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for a in range(n_cls):
            for b in range(n_cls):
                ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=9,
                        color="white" if cmn[a, b] > 0.6 else viz.TEXT)
        ax.set_xticks(range(n_cls), [n.replace(" ", "\n") for n in names], fontsize=7)
        ax.set_yticks(range(n_cls), names, fontsize=7); ax.grid(False)
        f1 = ens_df[(ens_df["model"] == m) & (ens_df["variant"] == v)]["macro_f1"].iloc[0]
        ax.set_title(f"{m} {v} (seed ensemble)\nmacro-F1 {f1:.3f}", fontsize=9)
        ax.set_xlabel("Predicted")
    axes[0, 0].set_ylabel("True")
    fig.tight_layout()
    viz.save(fig, out / "fig_confusion.png")


if __name__ == "__main__":
    main()
