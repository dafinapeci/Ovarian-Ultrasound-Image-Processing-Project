"""PHASE 4c - Do the geometric features differ between classes? (training data only)

A1  Per-class medians [IQR] of every feature (one representative image per group, so the
    mirrored / shifted copies of one scan do not count several times).
A2  Kruskal-Wallis H test per feature (non-parametric one-way ANOVA on ranks: no normality
    assumption, robust to the skewed size distributions) + effect size
        epsilon^2 = (H - k + 1) / (n - k)        (0 = no class effect, 1 = perfect separation)
A3  Clinically relevant PAIRS with Mann-Whitney U and the rank-biserial effect size
        r_rb = 1 - 2U / (n1 n2)                  (= P(X > Y) - P(X < Y), in [-1, 1])
    p-values Holm-corrected over all (feature x pair) tests.
    Pairs: Simple vs Complex cyst (internal echoes), PCOS vs Normal (follicle count),
    PCOS vs Dominant Follicle (many small vs one large), Dominant Follicle vs Simple Cyst
    (the classic look-alike: both are one round anechoic structure).
A4  Classical classifiers on the image-level features (random forest, logistic regression):
      anatomical features only    -> how much the segmentation-derived geometry carries
      nuisance features only      -> CONFOUND PROBE: how much acquisition alone reveals
      both
    5-fold StratifiedGroupKFold cross-validation on TRAIN, then fit on train and score on the
    VALIDATION representatives. The test split is NOT touched (reserved for Phase 5).
Outputs: outputs/phase4/analysis/
    .venv\\Scripts\\python scripts\\phase4_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kruskal, mannwhitneyu  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ovarian import viz  # noqa: E402
from ovarian.config import load_config  # noqa: E402
from ovarian.features.geometry import ANATOMICAL, NUISANCE  # noqa: E402
from ovarian.utils import set_seed  # noqa: E402
from ovarian.viz import plt  # noqa: E402

PAIRS = [("Simple Cyst", "Complex Cyst"), ("PCOS", "Normal"), ("PCOS", "Dominant Follicle"),
         ("Dominant Follicle", "Simple Cyst")]
BOX_FEATURES = [("n_objects", "Number of dark structures"), ("n_small", "Follicle-sized structures"),
                ("largest_rel_diameter", "Largest structure: rel. diameter"),
                ("largest_circularity", "Largest structure: circularity"),
                ("largest_solidity", "Largest structure: solidity"),
                ("largest_echo_ratio", "Largest structure: echo ratio"),
                ("dark_area_frac", "Dark area / sector"), ("cv_rel_diameter", "Size variability (CV)")]


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def models(seed: int) -> dict:
    imp = SimpleImputer(strategy="median", add_indicator=True)
    return {
        "random forest": make_pipeline(imp, RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1)),
        "logistic regression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                             LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)),
    }


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    viz.apply_style()
    out = cfg["paths"]["outputs"] / "phase4" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    names = cfg["class_names"]
    df = pd.read_csv(cfg["paths"]["outputs"] / "phase4" / "features_images.csv")
    train_all = df[df["split"] == "train"]
    train = train_all[train_all["group_rep"]]
    val = df[(df["split"] == "val") & (df["group_rep"])]
    print(f"Train representatives: {len(train)}  (all train images: {len(train_all)}), "
          f"validation representatives: {len(val)}")

    # ---------------------------------------------------------------- A1 descriptive table
    feats = ANATOMICAL + NUISANCE

    def med_iqr(s):
        s = s.dropna()
        return f"{s.median():.3g} [{s.quantile(.25):.3g}-{s.quantile(.75):.3g}]" if len(s) else "-"

    a1 = train.groupby("class_name")[feats].agg(med_iqr).T[names]
    a1.to_csv(out / "a1_class_medians.csv")
    print("\nA1 - median [IQR] per class (train representatives):\n", a1.to_string())

    # ---------------------------------------------------------------- A2 Kruskal-Wallis
    rows = []
    for f in feats:
        groups = [train.loc[train["class_name"] == c, f].dropna() for c in names]
        groups = [g for g in groups if len(g) > 1]
        H, p = kruskal(*groups)
        n, k = sum(len(g) for g in groups), len(groups)
        rows.append({"feature": f, "family": "anatomical" if f in ANATOMICAL else "nuisance",
                     "H": H, "p": p, "epsilon2": (H - k + 1) / (n - k), "n": n})
    a2 = pd.DataFrame(rows).sort_values("epsilon2", ascending=False)
    a2["p_holm"] = holm(a2["p"].to_numpy())
    a2.round(5).to_csv(out / "a2_kruskal.csv", index=False)
    print("\nA2 - Kruskal-Wallis across the 5 classes:\n", a2.round(4).to_string(index=False))

    # ---------------------------------------------------------------- A3 pairs
    rows = []
    for a, b in PAIRS:
        for f in ANATOMICAL:
            x = train.loc[train["class_name"] == a, f].dropna()
            y = train.loc[train["class_name"] == b, f].dropna()
            if len(x) < 3 or len(y) < 3:
                continue
            U, p = mannwhitneyu(x, y, alternative="two-sided")
            rows.append({"pair": f"{a} vs {b}", "feature": f, "median_a": x.median(), "median_b": y.median(),
                         "r_rb": 1 - 2 * U / (len(x) * len(y)), "p": p, "n_a": len(x), "n_b": len(y)})
    a3 = pd.DataFrame(rows)
    a3["p_holm"] = holm(a3["p"].to_numpy())
    a3["abs_r"] = a3["r_rb"].abs()
    a3 = a3.sort_values(["pair", "abs_r"], ascending=[True, False])
    a3.round(4).to_csv(out / "a3_pairs.csv", index=False)
    print("\nA3 - top 3 features per clinically relevant pair (Mann-Whitney, Holm-corrected):")
    for pair, d in a3.groupby("pair", sort=False):
        print(f"  {pair}:")
        for _, r in d.head(3).iterrows():
            print(f"     {r['feature']:<24} median {r['median_a']:.3g} vs {r['median_b']:.3g}  "
                  f"r_rb={r['r_rb']:+.2f}  p_holm={r['p_holm']:.2g}")

    # ---------------------------------------------------------------- A4 classifiers
    sets = {"anatomical": ANATOMICAL, "nuisance (confound probe)": NUISANCE, "anatomical + nuisance": ANATOMICAL + NUISANCE}
    y_tr, g_tr = train_all["label"].to_numpy(), train_all["group"].to_numpy()
    rows, fitted = [], {}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    for set_name, cols in sets.items():
        X_tr, X_va = train_all[cols].to_numpy(float), val[cols].to_numpy(float)
        for m_name, model in models(cfg["seed"]).items():
            f1s, bas = [], []
            for tr_idx, te_idx in cv.split(X_tr, y_tr, g_tr):
                model.fit(X_tr[tr_idx], y_tr[tr_idx])
                # score each CV fold on group representatives only
                te_rep = te_idx[train_all["group_rep"].to_numpy()[te_idx]]
                pred = model.predict(X_tr[te_rep])
                f1s.append(f1_score(y_tr[te_rep], pred, average="macro"))
                bas.append(balanced_accuracy_score(y_tr[te_rep], pred))
            model.fit(X_tr, y_tr)
            pv = model.predict(X_va)
            fitted[(set_name, m_name)] = (model, X_va, pv)
            rows.append({"features": set_name, "model": m_name,
                         "cv_macro_f1": np.mean(f1s), "cv_macro_f1_sd": np.std(f1s), "cv_bal_acc": np.mean(bas),
                         "val_macro_f1": f1_score(val["label"], pv, average="macro"),
                         "val_bal_acc": balanced_accuracy_score(val["label"], pv)})
    a4 = pd.DataFrame(rows)
    a4.round(4).to_csv(out / "a4_classifiers.csv", index=False)
    print("\nA4 - feature-based classifiers (chance macro-F1 ~ 0.20):\n", a4.round(3).to_string(index=False))

    # ---------------------------------------------------------------- A5 within-source
    # A4 showed that acquisition features alone predict the class about as well as anatomy:
    # each source (Kaggle cysts, Borna Normal/PCOS/DF) has its own image size, padding and
    # brightness. Inside ONE source those cues are (mostly) constant, so a within-source
    # comparison measures what the ANATOMY separates.
    rows = []
    for src, classes in (("kaggle", ["Simple Cyst", "Complex Cyst"]),
                         ("borna", ["Normal", "PCOS", "Dominant Follicle"])):
        tr = train_all[train_all["class_name"].isin(classes)]
        va = val[val["class_name"].isin(classes)]
        y_s, g_s = tr["label"].to_numpy(), tr["group"].to_numpy()
        for set_name, cols in (("anatomical", ANATOMICAL), ("nuisance (confound probe)", NUISANCE)):
            X_s, X_v = tr[cols].to_numpy(float), va[cols].to_numpy(float)
            model = models(cfg["seed"])["random forest"]
            f1s = []
            for tr_idx, te_idx in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["seed"]).split(X_s, y_s, g_s):
                model.fit(X_s[tr_idx], y_s[tr_idx])
                te_rep = te_idx[tr["group_rep"].to_numpy()[te_idx]]
                f1s.append(f1_score(y_s[te_rep], model.predict(X_s[te_rep]), average="macro"))
            model.fit(X_s, y_s)
            rows.append({"source": src, "classes": " / ".join(classes), "features": set_name,
                         "chance_f1": 1 / len(classes), "cv_macro_f1": np.mean(f1s), "cv_sd": np.std(f1s),
                         "val_macro_f1": f1_score(va["label"], model.predict(X_v), average="macro"),
                         "n_val": len(va)})
    a5 = pd.DataFrame(rows)
    a5.round(4).to_csv(out / "a5_within_source.csv", index=False)
    print("\nA5 - within-source random forest (macro-F1):\n", a5.round(3).to_string(index=False))

    # confusion matrix + permutation importance of the anatomical random forest on validation
    model, X_va, pv = fitted[("anatomical", "random forest")]
    cm = confusion_matrix(val["label"], pv, labels=range(len(names)))
    pd.DataFrame(cm, index=names, columns=names).to_csv(out / "a4_confusion_anatomical_rf_val.csv")
    imp = permutation_importance(model, X_va, val["label"], scoring="f1_macro", n_repeats=30,
                                 random_state=cfg["seed"])
    pi = pd.DataFrame({"feature": ANATOMICAL, "importance": imp.importances_mean,
                       "sd": imp.importances_std}).sort_values("importance", ascending=False)
    pi.round(4).to_csv(out / "a4_permutation_importance_val.csv", index=False)
    print("\nA4 - permutation importance (anatomical RF, validation, drop in macro-F1):\n",
          pi.round(3).to_string(index=False))
    (out / "summary.json").write_text(json.dumps({
        "train_representatives": int(len(train)), "val_representatives": int(len(val)),
        "best_anatomical_val_f1": float(a4[a4["features"] == "anatomical"]["val_macro_f1"].max()),
        "best_nuisance_val_f1": float(a4[a4["features"].str.startswith("nuisance")]["val_macro_f1"].max())}, indent=2))

    # ---------------------------------------------------------------- figures
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2))
    for ax, (f, title) in zip(axes.ravel(), BOX_FEATURES):
        data = [train.loc[train["class_name"] == c, f].dropna() for c in names]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={"color": viz.TEXT, "linewidth": 1.2})
        for patch, lab in zip(bp["boxes"], range(len(names))):
            patch.set_facecolor(viz.class_color(lab)); patch.set_alpha(0.75); patch.set_edgecolor("white")
        rng = np.random.default_rng(0)
        for lab, d in enumerate(data):
            ax.scatter(lab + 1 + rng.uniform(-0.15, 0.15, len(d)), d, s=4, color=viz.TEXT_2, alpha=0.35,
                       edgecolors="none")
        eps = a2.set_index("feature").loc[f, "epsilon2"]
        ax.set_title(f"{title}\nε² = {eps:.2f}", fontsize=9)
        ax.set_xticks(range(1, len(names) + 1), [n.replace(" ", "\n") for n in names], fontsize=7)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Geometric features per class (training data, one image per scan group)", fontweight="bold")
    fig.tight_layout()
    viz.save(fig, out / "fig_feature_boxplots.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    order = list(sets)
    x = np.arange(len(order))
    for j, m_name in enumerate(["random forest", "logistic regression"]):
        d = a4[a4["model"] == m_name].set_index("features").loc[order]
        ax.bar(x + (j - 0.5) * 0.38, d["cv_macro_f1"], 0.36, yerr=d["cv_macro_f1_sd"], capsize=2,
               color=viz.CLASS_COLORS[j], label=f"{m_name} (5-fold group CV)", edgecolor="white",
               error_kw={"elinewidth": 0.8, "ecolor": viz.TEXT_2})
        ax.scatter(x + (j - 0.5) * 0.38, d["val_macro_f1"], marker="D", s=18, color=viz.TEXT, zorder=3,
                   label="validation" if j == 0 else None)
    ax.axhline(0.2, color=viz.TEXT_2, lw=1, ls="--")
    ax.annotate("chance", (len(order) - 0.5, 0.2), xytext=(0, 3), textcoords="offset points", ha="right",
                fontsize=8, color=viz.TEXT_2)
    ax.set_xticks(x, order); ax.set_ylabel("Macro F1"); ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="x", visible=False)
    ax.set_title("Feature-based classification and confound probe")
    fig.tight_layout()
    viz.save(fig, out / "fig_classifiers.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.6 else viz.TEXT)
    ax.set_xticks(range(len(names)), [n.replace(" ", "\n") for n in names], fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
    ax.set_title("Anatomical-feature random forest (validation)")
    fig.tight_layout()
    viz.save(fig, out / "fig_confusion_anatomical_rf.png")


if __name__ == "__main__":
    main()
