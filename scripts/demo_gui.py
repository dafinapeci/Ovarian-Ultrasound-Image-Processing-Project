"""LIVE DEMO (window version) - the same pipeline as scripts/demo.py, with a graphical interface.

    .venv\\Scripts\\python scripts\\demo_gui.py

Left panel
    1. choose a TEST scan (0-93, never seen in training), a random one, or open any image file
    2. optionally degrade it (speckle, blur, low contrast, illumination, low resolution)
    3. choose the CNN (ResNet-18 or the own SmallCNN) and press Run
    4. sliders: change the CLAHE / Lee / opening / watershed parameters and watch every stage
       update live. The CNN always uses the frozen training settings (it was trained on them).
Tabs
    Step by step  - one stage at a time with a short explanation (keys: Left / Right)
    All stages    - every stage on one page
    CNN           - Experiment A (raw input) vs B (preprocessed input), Grad-CAM + probabilities
    Features      - table of the segmented structures (Phase 4 descriptors)
    Test results  - the saved figures and numbers of the whole test set

All image processing is done by the project code in src/ovarian, exactly as in the terminal
demo; this file only arranges the results in a window (Tkinter + Matplotlib).
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from skimage.filters import threshold_multiotsu  # noqa: E402

from ovarian.config import image_path, load_config  # noqa: E402
from ovarian.features.geometry import image_features, object_features  # noqa: E402
from ovarian.preprocessing.perturb import LEVELS, perturb  # noqa: E402
from ovarian.preprocessing.pipeline import params_from_config, preprocess  # noqa: E402
from ovarian.preprocessing.speckle_filters import EPS, estimate_noise_cv2, local_stats  # noqa: E402
from ovarian.segmentation.pipeline import segment  # noqa: E402
from ovarian.utils import imread_any  # noqa: E402
from ovarian.viz import CLASS_COLORS  # noqa: E402

VARIANTS = ("A_raw", "B_pre")
MODELS = {"ResNet-18 (pretrained)": "resnet18", "SmallCNN (own, from scratch)": "smallcnn"}
DEGRADATIONS = ["none", *LEVELS]

# colours (same family as the slides)
BERRY, DARK, TEAL = "#6D2E46", "#3B1726", "#028090"
BG, PANEL, TINT = "#F6F4F5", "#FFFFFF", "#F7EFF2"
TEXT, MUTED = "#262626", "#6B6B6B"
GOOD, BAD, WARN = "#1B8A5A", "#C0392B", "#B9770E"

RESULT_FIGURES = [
    ("Main result: Experiment A vs B (94 test scans)", "outputs/phase5/eval/fig_main_results.png"),
    ("Confusion matrices", "outputs/phase5/eval/fig_confusion.png"),
    ("Results per data source", "outputs/phase5/eval/fig_within_source.png"),
    ("Robustness: degraded test scans", "outputs/phase6/robustness/fig_robustness.png"),
    ("Degradation examples", "outputs/phase6/robustness/fig_perturb_examples.png"),
    ("Grad-CAM on cysts", "outputs/phase6/fig_gradcam_cysts.png"),
    ("Pipeline diagram", "outputs/phase6/fig_pipeline.png"),
    ("Speckle filters on phantoms", "outputs/phase2/phantom/fig_phantom_filters.png"),
    ("Segmentation stages on a PCOS phantom", "outputs/phase3/phantom/fig_seg_stages_pcos.png"),
    ("Watershed marker parameter", "outputs/phase3/phantom/fig_watershed_alpha.png"),
]


# ----------------------------------------------------------------------------------------
# computation (no Tk in here)
# ----------------------------------------------------------------------------------------
def to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)


def color_labels(gray: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Grey image with every labelled object in its own colour and a yellow outline."""
    rgb = np.dstack([gray] * 3).astype(np.float32) / 255
    rng = np.random.default_rng(1)
    for lab in range(1, int(labels.max()) + 1):
        m = labels == lab
        if m.any():
            rgb[m] = 0.45 * rgb[m] + 0.55 * rng.uniform(0.3, 1.0, 3)
    for lab in range(1, int(labels.max()) + 1):
        cs, _ = cv2.findContours((labels == lab).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (1.0, 1.0, 0.2), 1)
    return np.clip(rgb, 0, 1)


def frozen_params(cfg: dict) -> dict:
    return {"clip": float(cfg["preprocess"]["clahe"]["clip_limit"]),
            "lee": int(cfg["preprocess"]["filter"]["params"]["win"]),
            "lee_seg": int(cfg["preprocess"]["segmentation_filter"]["params"]["win"]),
            "open_r": int(cfg["segmentation"]["open_r"]),
            "alpha": float(cfg["segmentation"]["alpha"])}


def compute_stages(raw: np.ndarray, cfg: dict, prm: dict) -> dict:
    """Phases 2-4 for one image with the (possibly changed) parameters ``prm``."""
    timing = {}
    t = time.perf_counter()
    p_cnn = params_from_config(cfg)
    p_cnn["clahe"] = {**p_cnn["clahe"], "clip_limit": prm["clip"]}
    p_cnn["filter"] = {"name": "lee", "params": {"win": prm["lee"]}}
    pp = preprocess(raw, p_cnn)
    timing["CLAHE + Lee"] = time.perf_counter() - t

    t = time.perf_counter()
    p_seg = params_from_config(cfg, for_segmentation=True)
    p_seg["clahe"] = {**p_seg["clahe"], "clip_limit": prm["clip"]}
    p_seg["filter"] = {"name": "lee", "params": {"win": prm["lee_seg"]}}
    ps = preprocess(raw, p_seg)
    seg = segment(ps["final"], ps["sector"], {**cfg["segmentation"], "open_r": prm["open_r"],
                                              "alpha": prm["alpha"]})
    timing["Otsu + morphology + watershed"] = time.perf_counter() - t

    t = time.perf_counter()
    objs = object_features(seg["labels"], ps["standardized"], ps["sector"])
    feats = image_features(objs, ps["sector"], ps["valid"], ps["standardized"], raw.shape[:2])
    timing["features"] = time.perf_counter() - t

    # extra quantities only for the explanations on screen
    vals = ps["final"][ps["sector"] > 0]
    thresholds = threshold_multiotsu(vals, classes=3) if vals.size else np.array([0, 0])
    g = pp["intermediate"].astype(np.float32) / 255.0          # Lee input (after CLAHE)
    mu, var = local_stats(g, prm["lee"])
    cu2 = estimate_noise_cv2(g, prm["lee"])
    w_map = np.clip(1.0 - cu2 / (var / (mu * mu + EPS) + EPS), 0, 1)
    w_map[pp["sector"] == 0] = np.nan
    return {"pp": pp, "ps": ps, "seg": seg, "objs": objs, "feats": feats, "timing": timing,
            "thresholds": thresholds, "w_map": w_map, "cu2": cu2, "params": dict(prm)}


class CNNRunner:
    """Loads the trained seed ensembles once (lazily, so the window opens fast)."""

    def __init__(self, cfg: dict):
        self.cfg, self.nets, self.cams = cfg, {}, {}
        self.lock = threading.Lock()          # one CNN job at a time (Grad-CAM keeps state)

    def _load(self, model: str, variant: str):
        from ovarian.models.evaluate import GradCAM
        from ovarian.models.infer import load_ensemble
        from ovarian.models.nets import gradcam_target
        key = (model, variant)
        if key not in self.nets:
            self.nets[key] = load_ensemble(self.cfg, model, variant)
            cam_net = load_ensemble(self.cfg, model, variant, seeds=[self.cfg["phase5"]["seeds"][0]])[0]
            self.cams[key] = GradCAM(cam_net, gradcam_target(cam_net, model))
        return self.nets[key], self.cams[key]

    def run(self, raw: np.ndarray, model: str) -> dict:
        with self.lock:
            return self._run(raw, model)

    def _run(self, raw: np.ndarray, model: str) -> dict:
        from ovarian.models.infer import predict_proba, to_tensor, variant_input
        out = {"probs": {}, "cams": {}, "inputs": {}, "timing": {}}
        for v in VARIANTS:
            t = time.perf_counter()
            nets, cam = self._load(model, v)
            x_img = variant_input(raw, self.cfg, v)
            x = to_tensor(x_img, self.cfg["phase5"]["image_size"])
            out["probs"][v] = predict_proba(nets, x)[0]
            c, _ = cam(x)
            out["cams"][v] = cv2.resize(c, x_img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            out["inputs"][v] = x_img
            out["timing"][f"CNN {v}"] = time.perf_counter() - t
        return out


# ----------------------------------------------------------------------------------------
# small drawing helpers
# ----------------------------------------------------------------------------------------
def show(ax, img, title="", cmap="gray", vmin=0, vmax=255):
    if img.ndim == 2 and img.dtype == np.uint8:
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    elif img.ndim == 2:
        ax.imshow(img, cmap=cmap)
    else:
        ax.imshow(img)
    ax.set_title(title, fontsize=9, color=TEXT)
    ax.axis("off")


def hist(ax, img, mask, color, label):
    v = img[mask > 0]
    ax.hist(v, bins=64, range=(0, 255), color=color, alpha=0.75, label=label)
    ax.set_yticks([])
    ax.set_xlim(0, 255)
    ax.tick_params(labelsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def sector_outline(gray, sector):
    rgb = np.dstack([gray] * 3).copy()
    cs, _ = cv2.findContours((sector > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, cs, -1, (255, 220, 0), 1)
    return rgb


# ----------------------------------------------------------------------------------------
# the window
# ----------------------------------------------------------------------------------------
class DemoApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.cfg = load_config()
        self.names = self.cfg["class_names"]
        self.frozen = frozen_params(self.cfg)
        all_df = pd.read_csv(self.cfg["paths"]["splits"] / "all.csv")
        self.all_df = all_df
        self.test = (all_df[(all_df["split"] == "test") & all_df["group_rep"]]
                     .sort_values("rel_path").reset_index(drop=True))
        self.runner = CNNRunner(self.cfg)
        self.queue: queue.Queue = queue.Queue()
        self.run_id = 0
        self.S: dict | None = None          # everything about the current image
        self.stage = 0
        self.file_path: Path | None = None  # set when "Open image" was used
        self._pending = None

        self.dpi = root.winfo_fpixels("1i")
        self._styles()
        self._layout()
        self._bind_keys()
        self.root.after(100, self._poll)
        self.root.after(300, self.run)
        threading.Thread(target=self._warm_up, daemon=True).start()

    # ---------------- look ----------------
    def _styles(self):
        self.root.title("Ovarian ultrasound: image processing + CNN, live demo")
        self.root.configure(bg=BG)
        st = ttk.Style(self.root)
        st.theme_use("clam")
        base = ("Segoe UI", 10)
        st.configure(".", font=base, background=BG, foreground=TEXT)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("Panel.TLabel", background=PANEL)
        st.configure("Head.TLabel", background=PANEL, foreground=BERRY, font=("Segoe UI Semibold", 11))
        st.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9))
        st.configure("Card.TLabel", background=TINT, font=("Segoe UI", 10))
        st.configure("CardBig.TLabel", background=TINT, font=("Segoe UI Semibold", 11))
        st.configure("Panel.TRadiobutton", background=PANEL)
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", padding=(14, 6), font=("Segoe UI Semibold", 10))
        st.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", BERRY)])
        st.configure("Accent.TButton", background=BERRY, foreground="white",
                     font=("Segoe UI Semibold", 11), padding=(10, 8), borderwidth=0)
        st.map("Accent.TButton", background=[("active", DARK), ("disabled", "#B9A3AC")])
        st.configure("TButton", padding=(8, 5))
        st.configure("Nav.TButton", font=("Segoe UI Semibold", 10), padding=(12, 6))
        st.configure("Treeview", rowheight=int(22 * self.dpi / 96), font=("Consolas", 10))
        st.configure("Treeview.Heading", font=("Segoe UI Semibold", 9))
        st.configure("TProgressbar", background=TEAL)

    def _layout(self):
        header = tk.Frame(self.root, bg=DARK)
        header.pack(fill="x")
        tk.Label(header, text="Ovarian ultrasound: segmentation and classification", bg=DARK, fg="white",
                 font=("Cambria", 17, "bold")).pack(side="left", padx=16, pady=(10, 10))
        tk.Label(header, text="CENG471 term project, live demo", bg=DARK, fg="#E8C9D4",
                 font=("Segoe UI", 10)).pack(side="left", padx=4)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)

        side_outer = ttk.Frame(body, style="Panel.TFrame", width=int(3.6 * self.dpi))
        side_outer.pack(side="left", fill="y", padx=(10, 6), pady=10)
        side_outer.pack_propagate(False)
        self._sidebar(side_outer)

        self.nb = ttk.Notebook(body)
        self.nb.pack(side="left", fill="both", expand=True, padx=(4, 10), pady=10)
        self._tab_steps()
        self._tab_overview()
        self._tab_cnn()
        self._tab_features()
        self._tab_results()
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self.redraw())

        bar = tk.Frame(self.root, bg="#EDE7EA")
        bar.pack(fill="x", side="bottom")
        self.status = tk.StringVar(value="Loading ...")
        tk.Label(bar, textvariable=self.status, bg="#EDE7EA", fg=TEXT, anchor="w",
                 font=("Segoe UI", 9)).pack(side="left", fill="x", expand=True, padx=10, pady=3)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=160)
        self.progress.pack(side="right", padx=10, pady=3)

    def _section(self, parent, text):
        ttk.Label(parent, text=text, style="Head.TLabel").pack(anchor="w", padx=12, pady=(12, 4))

    def _sidebar(self, p):
        self._section(p, "1  Image")
        self.scan_var = tk.StringVar()
        values = [f"{i:2d}  {r['class_name']:<17}  {Path(r['rel_path']).name}" for i, r in self.test.iterrows()]
        self.scan_box = ttk.Combobox(p, textvariable=self.scan_var, values=values, state="readonly",
                                     font=("Consolas", 9), height=20)
        self.scan_box.pack(fill="x", padx=12)
        start = 32 if len(values) > 32 else 0   # many follicles, clean segmentation
        self.scan_box.current(start)
        self.scan_box.bind("<<ComboboxSelected>>", lambda e: self._use_test_scan())
        row = ttk.Frame(p, style="Panel.TFrame")
        row.pack(fill="x", padx=12, pady=(6, 0))
        ttk.Button(row, text="Random test scan", command=self.random_scan).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Open image file ...", command=self.open_file).pack(side="left", expand=True,
                                                                                 fill="x", padx=(6, 0))
        ttk.Label(p, text="Test scans 0-93 were never seen in training.", style="Muted.TLabel").pack(
            anchor="w", padx=12, pady=(3, 0))

        self._section(p, "2  Challenging case")
        row = ttk.Frame(p, style="Panel.TFrame")
        row.pack(fill="x", padx=12)
        self.deg_var = tk.StringVar(value="none")
        box = ttk.Combobox(row, textvariable=self.deg_var, values=DEGRADATIONS, state="readonly", width=13)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self.run())
        self.level_var = tk.StringVar(value="severe")
        for lv in ("moderate", "severe"):
            ttk.Radiobutton(row, text=lv, value=lv, variable=self.level_var, style="Panel.TRadiobutton",
                            command=lambda: self.run() if self.deg_var.get() != "none" else None).pack(
                side="left", padx=(8, 0))

        self._section(p, "3  CNN")
        self.model_var = tk.StringVar(value="ResNet-18 (pretrained)")
        for label in MODELS:
            ttk.Radiobutton(p, text=label, value=label, variable=self.model_var, style="Panel.TRadiobutton",
                            command=self.run_cnn).pack(anchor="w", padx=12)

        self.run_btn = ttk.Button(p, text="Run the whole pipeline   (F5)", style="Accent.TButton", command=self.run)
        self.run_btn.pack(fill="x", padx=12, pady=(12, 4))

        # result card
        card = tk.Frame(p, bg=TINT, highlightthickness=0)
        card.pack(fill="x", padx=12, pady=(8, 0))
        self.card_true = ttk.Label(card, text="true class: -", style="CardBig.TLabel")
        self.card_true.pack(anchor="w", padx=10, pady=(8, 2))
        self.card_a = tk.Label(card, text="A raw input:  -", bg=TINT, font=("Segoe UI", 10), anchor="w")
        self.card_a.pack(fill="x", padx=10)
        self.card_b = tk.Label(card, text="B preprocessed:  -", bg=TINT, font=("Segoe UI", 10), anchor="w")
        self.card_b.pack(fill="x", padx=10, pady=(0, 8))

        # parameter sliders
        self._section(p, "4  Try other parameters")
        self.sliders = {}
        specs = [("clip", "CLAHE clip limit", 0.0, 6.0, 0.5),
                 ("lee", "Lee window (CNN input)", 3, 21, 2),
                 ("lee_seg", "Lee window (segmentation)", 3, 31, 2),
                 ("open_r", "Opening radius", 0, 6, 1),
                 ("alpha", "Watershed marker alpha", 0.02, 0.40, 0.02)]
        for key, label, lo, hi, step in specs:
            var = tk.DoubleVar(value=self.frozen[key])
            fr = ttk.Frame(p, style="Panel.TFrame")
            fr.pack(fill="x", padx=12, pady=(2, 0))
            top = ttk.Frame(fr, style="Panel.TFrame")
            top.pack(fill="x")
            ttk.Label(top, text=f"{label}  (frozen {self.frozen[key]:g})", style="Panel.TLabel",
                      font=("Segoe UI", 9)).pack(side="left")
            val = ttk.Label(top, text=f"{self.frozen[key]:g}", style="Panel.TLabel",
                            font=("Segoe UI Semibold", 9), foreground=BERRY)
            val.pack(side="right")
            var.trace_add("write", lambda *_a, v=var, lab=val: lab.configure(text=f"{v.get():g}"))

            def moved(_v, k=key, v=var, lo=lo, step=step):
                snapped = round(lo + round((v.get() - lo) / step) * step, 3)   # sliders move in steps
                if abs(snapped - v.get()) > 1e-9:
                    v.set(snapped)
                self._slider_moved(k)
            ttk.Scale(fr, from_=lo, to=hi, orient="horizontal", variable=var, command=moved).pack(fill="x")
            self.sliders[key] = var
        row = ttk.Frame(p, style="Panel.TFrame")
        row.pack(fill="x", padx=12, pady=(4, 0))
        ttk.Button(row, text="Reset to frozen values", command=self.reset_params).pack(side="left")
        self.param_note = ttk.Label(p, text="", style="Muted.TLabel", wraplength=int(3.3 * self.dpi))
        self.param_note.pack(anchor="w", padx=12, pady=(4, 0))

        ttk.Button(p, text="Save figures to outputs/demo", command=self.save_figures).pack(
            side="bottom", fill="x", padx=12, pady=12)

    def _canvas(self, parent):
        fig = Figure(dpi=self.dpi, facecolor=PANEL, layout="constrained")
        cv = FigureCanvasTkAgg(fig, master=parent)
        cv.get_tk_widget().configure(bg=PANEL, highlightthickness=0)
        return fig, cv

    def _tab_steps(self):
        tab = ttk.Frame(self.nb, style="Panel.TFrame")
        self.nb.add(tab, text="  Step by step  ")
        right = ttk.Frame(tab, style="Panel.TFrame", width=int(3.4 * self.dpi))
        right.pack(side="right", fill="y", padx=(0, 10), pady=10)
        right.pack_propagate(False)
        self.step_fig, self.step_cv = self._canvas(tab)
        self.step_cv.get_tk_widget().pack(side="left", fill="both", expand=True, padx=6, pady=6)

        self.stage_list = tk.Listbox(right, height=len(STAGES), font=("Segoe UI", 10), activestyle="none",
                                     selectbackground=BERRY, selectforeground="white", bd=0,
                                     highlightthickness=1, highlightcolor="#E0D3D9", relief="flat")
        for s in STAGES:
            self.stage_list.insert("end", "  " + s[0])
        self.stage_list.pack(fill="x", pady=(4, 8))
        self.stage_list.bind("<<ListboxSelect>>", self._stage_clicked)
        nav = ttk.Frame(right, style="Panel.TFrame")
        nav.pack(fill="x")
        ttk.Button(nav, text="<  Back", style="Nav.TButton", command=lambda: self.goto(self.stage - 1)).pack(
            side="left", expand=True, fill="x")
        ttk.Button(nav, text="Next  >", style="Nav.TButton", command=lambda: self.goto(self.stage + 1)).pack(
            side="left", expand=True, fill="x", padx=(6, 0))
        self.explain = tk.Text(right, wrap="word", font=("Segoe UI", 10), bg=TINT, fg=TEXT, bd=0,
                               padx=10, pady=8, height=10, spacing2=2, spacing3=4)
        self.explain.pack(fill="both", expand=True, pady=(8, 0))
        self.explain.tag_configure("h", font=("Segoe UI Semibold", 11), foreground=BERRY)
        self.explain.tag_configure("m", font=("Consolas", 9), foreground=DARK)

    def _tab_overview(self):
        tab = ttk.Frame(self.nb, style="Panel.TFrame")
        self.nb.add(tab, text="  All stages  ")
        self.over_fig, self.over_cv = self._canvas(tab)
        self.over_cv.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

    def _tab_cnn(self):
        tab = ttk.Frame(self.nb, style="Panel.TFrame")
        self.nb.add(tab, text="  CNN: A vs B  ")
        self.cnn_fig, self.cnn_cv = self._canvas(tab)
        self.cnn_cv.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

    def _tab_features(self):
        tab = ttk.Frame(self.nb, style="Panel.TFrame")
        self.nb.add(tab, text="  Features  ")
        left = ttk.Frame(tab, style="Panel.TFrame")
        left.pack(side="left", fill="both", expand=True)
        self.feat_fig, self.feat_cv = self._canvas(left)
        self.feat_cv.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        right = ttk.Frame(tab, style="Panel.TFrame")
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)
        self.feat_summary = tk.Text(right, wrap="word", font=("Segoe UI", 10), bg=TINT, bd=0, padx=10,
                                    pady=8, height=9)
        self.feat_summary.pack(fill="x")
        self.feat_summary.tag_configure("h", font=("Segoe UI Semibold", 11), foreground=BERRY)
        cols = ("#", "area px", "rel. diam.", "circularity", "solidity", "eccentric.", "echo ratio")
        self.tree = ttk.Treeview(right, columns=cols, show="headings")
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=80, anchor="e")
        self.tree.pack(fill="both", expand=True, pady=(8, 0))
        ttk.Label(right, text="rel. diam. = equivalent diameter / diameter of the scan sector (no mm "
                  "calibration). circularity = 4 pi A / P^2 (Crofton perimeter). echo ratio = mean "
                  "inside / mean of a ring around the object (< 1 means darker than the tissue).",
                  style="Muted.TLabel", wraplength=int(5 * self.dpi)).pack(anchor="w", pady=(6, 0))

    def _tab_results(self):
        tab = ttk.Frame(self.nb, style="Panel.TFrame")
        self.nb.add(tab, text="  Test results  ")
        top = ttk.Frame(tab, style="Panel.TFrame")
        top.pack(fill="x", padx=10, pady=(10, 0))
        ttk.Label(top, text="Figure:", style="Panel.TLabel").pack(side="left")
        self.res_items = [(t, ROOT / p) for t, p in RESULT_FIGURES if (ROOT / p).exists()]
        self.res_var = tk.StringVar(value=self.res_items[0][0] if self.res_items else "")
        box = ttk.Combobox(top, textvariable=self.res_var, values=[t for t, _ in self.res_items],
                           state="readonly", width=55)
        box.pack(side="left", padx=8)
        box.bind("<<ComboboxSelected>>", lambda e: self.draw_results())
        cols = ("model", "input", "macro-F1", "accuracy", "Kaggle cysts F1", "Borna F1")
        self.res_tree = ttk.Treeview(tab, columns=cols, show="headings", height=4)
        for c in cols:
            self.res_tree.heading(c, text=c)
            self.res_tree.column(c, width=110, anchor="center")
        self.res_tree.pack(fill="x", padx=10, pady=8)
        ens = ROOT / "outputs/phase5/eval/ensemble.csv"
        if ens.exists():
            d = pd.read_csv(ens)
            d = d[d["variant"].isin(VARIANTS)]
            for _, r in d.iterrows():
                self.res_tree.insert("", "end", values=(r["model"], r["variant"], f"{r['macro_f1']:.3f}",
                                                        f"{r['accuracy']:.3f}", f"{r['kaggle_macro_f1']:.3f}",
                                                        f"{r['borna_macro_f1']:.3f}"))
        self.res_fig, self.res_cv = self._canvas(tab)
        self.res_cv.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=(0, 6))

    def _bind_keys(self):
        self.root.bind("<Right>", lambda e: self.goto(self.stage + 1))
        self.root.bind("<Left>", lambda e: self.goto(self.stage - 1))
        self.root.bind("<F5>", lambda e: self.run())

    # ---------------- actions ----------------
    def _warm_up(self):
        try:
            with self.runner.lock:
                for v in VARIANTS:
                    self.runner._load(MODELS[self.model_var.get()], v)
        except Exception:  # noqa: BLE001  (shown later when Run is pressed)
            pass

    def _use_test_scan(self):
        self.file_path = None
        self.run()

    def random_scan(self):
        self.scan_box.current(int(np.random.default_rng().integers(len(self.test))))
        self._use_test_scan()

    def open_file(self):
        f = filedialog.askopenfilename(title="Open an ultrasound image",
                                       filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                                                  ("All files", "*.*")])
        if f:
            self.file_path = Path(f)
            self.run()

    def current_source(self):
        if self.file_path is not None:
            p = self.file_path
            hit = self.all_df[self.all_df["rel_path"].str.split("/").str[-1] == p.name]
            row = hit.iloc[0].to_dict() if len(hit) == 1 else None
            return p, row, None
        i = self.scan_box.current()
        row = self.test.iloc[i].to_dict()
        return image_path(self.cfg, row["rel_path"]), row, i

    def params(self) -> dict:
        prm = {k: v.get() for k, v in self.sliders.items()}
        for k in ("lee", "lee_seg", "open_r"):
            prm[k] = int(round(prm[k]))
        for k in ("lee", "lee_seg"):
            prm[k] += 1 - prm[k] % 2                       # odd window
        prm["clip"] = round(prm["clip"], 2)
        prm["alpha"] = round(prm["alpha"], 3)
        return prm

    def run(self):
        """Read + degrade the image, Phases 2-4 now, the CNN in a background thread."""
        path, row, idx = self.current_source()
        raw = imread_any(path)
        if raw is None:
            messagebox.showerror("Cannot read image", str(path))
            return
        clean = raw
        deg, lvl = self.deg_var.get(), self.level_var.get()
        if deg != "none":
            raw = perturb(raw, deg, LEVELS[deg][lvl], seed=0)
        S = {"path": path, "row": row, "idx": idx, "raw": raw, "clean": clean, "deg": deg, "level": lvl,
             "cnn": None, "model": MODELS[self.model_var.get()]}
        S.update(compute_stages(raw, self.cfg, self.params()))
        self.S = S
        true = row["class_name"] if row else "unknown"
        self.card_true.configure(text=f"true class: {true}")
        if row is not None and row["split"] != "test":
            messagebox.showwarning("Training image", f"This image is in the {row['split'].upper()} split: the "
                                   "networks have seen it (or a copy) in training, so its prediction proves nothing.")
        self._update_param_note()
        self.redraw()
        self.run_cnn()

    def run_cnn(self):
        if self.S is None:
            return
        self.run_id += 1
        rid, raw, model = self.run_id, self.S["raw"], MODELS[self.model_var.get()]
        self.S["cnn"], self.S["model"] = None, model
        self.card_a.configure(text="A raw input:  running ...", fg=MUTED)
        self.card_b.configure(text="B preprocessed:  running ...", fg=MUTED)
        self.progress.start(12)
        self.status.set(f"{self.S['path'].name}: running the {model} seed ensembles (3 seeds x 2 inputs) "
                        "+ Grad-CAM ...")

        def work():
            try:
                self.queue.put(("cnn", rid, self.runner.run(raw, model)))
            except Exception as e:  # noqa: BLE001
                self.queue.put(("error", rid, e))
        threading.Thread(target=work, daemon=True).start()
        self.redraw()

    def _poll(self):
        try:
            while True:
                kind, rid, data = self.queue.get_nowait()
                if rid != self.run_id or self.S is None:
                    continue
                self.progress.stop()
                if kind == "error":
                    self.status.set(f"CNN error: {data}")
                    messagebox.showerror("CNN error", str(data))
                    continue
                self.S["cnn"] = data
                self._update_card()
                self.redraw()
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _update_card(self):
        S, c = self.S, self.S["cnn"]
        true = S["row"]["class_name"] if S["row"] else None
        for v, lab, name in ((VARIANTS[0], self.card_a, "A raw input"), (VARIANTS[1], self.card_b, "B preprocessed")):
            k = int(np.argmax(c["probs"][v]))
            ok = true is None or self.names[k] == true
            mark = "" if true is None else ("   correct" if ok else "   wrong")
            lab.configure(text=f"{name}:  {self.names[k]}  ({c['probs'][v][k]:.2f}){mark}",
                          fg=TEXT if true is None else (GOOD if ok else BAD))
        t = {**S["timing"], **c["timing"]}
        self.status.set(f"{S['path'].name}   |   " + "   ".join(f"{k} {1000 * s:.0f} ms" for k, s in t.items()))

    def _slider_moved(self, _key):
        if self._pending:
            self.root.after_cancel(self._pending)
        self._pending = self.root.after(200, self._recompute)

    def _recompute(self):
        self._pending = None
        if self.S is None:
            return
        self.S.update(compute_stages(self.S["raw"], self.cfg, self.params()))
        self._update_param_note()
        self.redraw()

    def _update_param_note(self):
        prm = self.params()
        changed = [k for k in prm if abs(prm[k] - self.frozen[k]) > 1e-9]
        if changed:
            self.param_note.configure(text="Parameters changed: stages 3-9 show the new values. The CNN still "
                                      "uses the frozen settings it was trained with.", foreground=WARN)
        else:
            self.param_note.configure(text="Frozen values (chosen in the phantom experiments).", foreground=MUTED)

    def reset_params(self):
        for k, v in self.sliders.items():
            v.set(self.frozen[k])
        self._recompute()

    def _stage_clicked(self, _e):
        sel = self.stage_list.curselection()
        if sel:
            self.goto(sel[0])

    def goto(self, i):
        self.stage = max(0, min(len(STAGES) - 1, i))
        self.nb.select(0)
        self.redraw()

    # ---------------- drawing ----------------
    def redraw(self):
        if self.S is None:
            return
        tab = self.nb.index(self.nb.select())
        [self.draw_steps, self.draw_overview, self.draw_cnn, self.draw_features, self.draw_results][tab]()

    def draw_steps(self):
        self.stage_list.selection_clear(0, "end")
        self.stage_list.selection_set(self.stage)
        self.stage_list.see(self.stage)
        fig = self.step_fig
        fig.clear()
        title, fn = STAGES[self.stage]
        text = fn(self, fig, self.S)
        fig.suptitle(title.split("  ", 1)[1] if "  " in title else title, fontsize=12,
                     fontweight="bold", color=BERRY)
        self.step_cv.draw_idle()
        self.explain.configure(state="normal")
        self.explain.delete("1.0", "end")
        self.explain.insert("end", title + "\n", "h")
        for part in text:
            self.explain.insert("end", part[0], part[1] if len(part) > 1 else ())
        self.explain.configure(state="disabled")

    def draw_overview(self):
        S, fig = self.S, self.over_fig
        fig.clear()
        pp, ps, seg = S["pp"], S["ps"], S["seg"]
        panels = [(to_rgb(S["raw"]), "1 input" + (f" + {S['deg']}" if S["deg"] != "none" else "")),
                  (sector_outline(pp["standardized"], pp["sector"]), "2 standardised"),
                  (pp["intermediate"], f"3 CLAHE {S['params']['clip']:g}"),
                  (pp["final"], f"4 Lee {S['params']['lee']} = input B"),
                  (seg["mask_stages"]["threshold"], "5 Otsu, 3 classes"),
                  (seg["mask_stages"]["filled"], f"6 opening r{S['params']['open_r']} + fill"),
                  (color_labels(ps["standardized"], seg["labels"]), f"7 watershed: {S['feats']['n_objects']}"),
                  (edge_overlay(S), "8 Canny edges")]
        c = S["cnn"]
        for j, v in enumerate(VARIANTS):
            if c:
                k = int(np.argmax(c["probs"][v]))
                panels.append((cam_overlay(c, v), f"{9 + j} {'A raw' if j == 0 else 'B pre'}: "
                               f"{self.names[k]} {c['probs'][v][k]:.2f}"))
            else:
                panels.append((None, f"{9 + j} Grad-CAM {v}"))
        axs = fig.subplots(2, 5)
        for ax, (img, t) in zip(axs.ravel(), panels):
            if img is None:
                ax.text(0.5, 0.5, "CNN running ...", ha="center", va="center", color=MUTED)
                ax.set_title(t, fontsize=9)
                ax.axis("off")
            else:
                show(ax, img, t)
                ax.title.set_fontsize(8.5)
        fig.suptitle(self._title(), fontsize=12, fontweight="bold", color=BERRY)
        self.over_cv.draw_idle()

    def draw_cnn(self):
        S, fig = self.S, self.cnn_fig
        fig.clear()
        draw_cnn_panel(self, fig, S, big=True)
        fig.suptitle(self._title(), fontsize=12, fontweight="bold", color=BERRY)
        self.cnn_cv.draw_idle()

    def draw_features(self):
        S, fig = self.S, self.feat_fig
        fig.clear()
        ax = fig.add_subplot(111)
        numbered(ax, S)
        self.feat_cv.draw_idle()
        for i in self.tree.get_children():
            self.tree.delete(i)
        for j, o in enumerate(sorted(S["objs"], key=lambda o: -o["area"]), 1):
            self.tree.insert("", "end", values=(j, f"{o['area']:.0f}", f"{o['rel_diameter']:.3f}",
                                                f"{o['circularity']:.2f}", f"{o['solidity']:.2f}",
                                                f"{o['eccentricity']:.2f}", f"{o['echo_ratio']:.2f}"))
        f = S["feats"]
        self.feat_summary.configure(state="normal")
        self.feat_summary.delete("1.0", "end")
        self.feat_summary.insert("end", "Image-level features (Phase 4)\n", "h")
        lines = [f"structures found: {f['n_objects']}",
                 f"follicle-sized (rel. diameter < 0.10): {f['n_small']}",
                 f"dark area / scan sector: {f['dark_area_frac']:.3f}"]
        if S["objs"]:
            lines += [f"largest: rel. diameter {f['largest_rel_diameter']:.3f}, circularity "
                      f"{f['largest_circularity']:.2f}, solidity {f['largest_solidity']:.2f}",
                      f"largest: echo ratio {f['largest_echo_ratio']:.2f}, internal CV {f['largest_internal_cv']:.2f}"]
        lines.append("Typical patterns: PCOS = many small round follicles; simple cyst = one large, round, "
                     "very dark object; complex cyst = large object with echoes inside (higher echo ratio).")
        self.feat_summary.insert("end", "\n".join(lines))
        self.feat_summary.configure(state="disabled")

    def draw_results(self):
        fig = self.res_fig
        fig.clear()
        hit = [p for t, p in self.res_items if t == self.res_var.get()]
        if hit:
            ax = fig.add_subplot(111)
            img = cv2.cvtColor(imread_any(hit[0], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            ax.imshow(img, interpolation="antialiased")
            ax.axis("off")
        self.res_cv.draw_idle()

    def _title(self):
        S = self.S
        true = S["row"]["class_name"] if S["row"] else "unknown"
        idx = f"test scan {S['idx']}: " if S["idx"] is not None else ""
        deg = f"   |   degraded: {S['deg']} ({S['level']})" if S["deg"] != "none" else ""
        return f"{idx}{S['path'].name}   (true class: {true}){deg}"

    def save_figures(self):
        if self.S is None:
            return
        out = ROOT / "outputs" / "demo"
        out.mkdir(parents=True, exist_ok=True)
        tag = f"_{self.S['deg']}_{self.S['level']}" if self.S["deg"] != "none" else ""
        stem = f"gui_{self.S['path'].stem}_{self.S['model']}{tag}"
        saved = []
        for name, fig, draw in (("stages", self.over_fig, self.draw_overview), ("cnn", self.cnn_fig, self.draw_cnn)):
            draw()
            fig.savefig(out / f"{stem}_{name}.png", dpi=150, facecolor="white")
            saved.append(f"{stem}_{name}.png")
        self.redraw()
        self.status.set("saved: " + ", ".join(saved) + f"  in {out}")


# ----------------------------------------------------------------------------------------
# stage pages: each draws on the figure and returns the explanation [(text, tag), ...]
# ----------------------------------------------------------------------------------------
def edge_overlay(S):
    g = S["ps"]["standardized"]
    rgb = np.dstack([g] * 3).copy()
    rgb[S["seg"]["edges"] > 0] = (255, 60, 60)
    return rgb


def cam_overlay(c, v):
    base = np.dstack([c["inputs"][v][:, :, 0]] * 3).astype(np.float32) / 255
    import matplotlib
    heat = matplotlib.colormaps["jet"](c["cams"][v])[:, :, :3]
    return np.clip(0.6 * base + 0.4 * heat, 0, 1)


def numbered(ax, S):
    show(ax, color_labels(S["ps"]["standardized"], S["seg"]["labels"]),
         f"{S['feats']['n_objects']} structures, numbered by size")
    for j, o in enumerate(sorted(S["objs"], key=lambda o: -o["area"]), 1):
        ax.text(o["cx"], o["cy"], str(j), color="white", fontsize=9, fontweight="bold", ha="center",
                va="center", bbox=dict(boxstyle="round,pad=0.15", fc=BERRY, ec="none", alpha=0.85))


def draw_cnn_panel(app, fig, S, big=False):
    c = S["cnn"]
    names = app.names
    if c is None:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "The CNN is running ...\n(first run loads the networks, a few seconds)",
                ha="center", va="center", fontsize=12, color=MUTED)
        ax.axis("off")
        return
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1])
    true = S["row"]["class_name"] if S["row"] else None
    for j, v in enumerate(VARIANTS):
        ax = fig.add_subplot(gs[0, j])
        k = int(np.argmax(c["probs"][v]))
        show(ax, cam_overlay(c, v), f"{'A' if j == 0 else 'B'}: {'raw' if j == 0 else 'preprocessed'} input "
             f"({v})\nprediction: {names[k]}  ({c['probs'][v][k]:.2f})")
        if true:
            ax.title.set_color(GOOD if names[k] == true else BAD)
    ax = fig.add_subplot(gs[1, :])
    y = np.arange(len(names))
    h = 0.38
    for j, v in enumerate(VARIANTS):
        ax.barh(y + (j - 0.5) * h, c["probs"][v], h * 0.92, color=[TEAL, BERRY][j],
                label=f"{v} ({'raw' if j == 0 else 'preprocessed'})")
        for yi, p in zip(y, c["probs"][v]):
            if p > 0.02:
                ax.text(p + 0.01, yi + (j - 0.5) * h, f"{p:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [f"{n}{'   <- true' if n == true else ''}" for n in names], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(f"probability (mean of 3 seeds, {S['model']})", fontsize=9)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def st_input(app, fig, S):
    raw = S["raw"]
    if S["deg"] != "none":
        a1, a2 = fig.subplots(1, 2)
        show(a1, to_rgb(S["clean"]), "original scan")
        show(a2, to_rgb(raw), f"degraded: {S['deg']} ({S['level']})")
    else:
        show(fig.add_subplot(111), to_rgb(raw), "")
    true = S["row"]["class_name"] if S["row"] else "unknown"
    t = [(f"File: {S['path'].name}\nTrue class: {true}\nSize: {raw.shape[1]} x {raw.shape[0]} px, "
          f"{'colour' if raw.ndim == 3 else 'grey'}\n\n",),
         ("A B-mode ultrasound image: fluid (follicles, cysts) reflects no echoes and looks BLACK, "
          "tissue looks grey. The grainy texture is speckle, a multiplicative interference pattern.\n",)]
    if S["deg"] != "none":
        t.append((f"\nThe scan was degraded on purpose ({S['deg']}, {S['level']}, value "
                  f"{LEVELS[S['deg']][S['level']]:g}) to test a challenging case. Nothing was retrained.\n",))
    return t


def st_standard(app, fig, S):
    pp = S["pp"]
    a1, a2 = fig.subplots(1, 2)
    show(a1, to_rgb(S["raw"]), "input")
    show(a2, sector_outline(pp["standardized"], pp["sector"]), "standardised 256 x 256, sector in yellow")
    n_ov = int((pp["overlay"] > 0).sum()) if pp["overlay"] is not None else 0
    return [("1. Grey: ",), ("Y = 0.299 R + 0.587 G + 0.114 B\n", "m"),
            (f"2. Coloured markers (calipers, text) found by channel spread and removed by Telea "
             f"inpainting ({n_ov} px here).\n",),
            ("3. Letterbox to 256 x 256: the long side is scaled, the rest padded, so round follicles "
             "stay round.\n",),
            ("4. Scan sector mask: low threshold + closing + largest contour. Everything outside is set "
             "to 0 in Experiment B.\n",),
            ("\ncode: ", "m"), ("preprocessing/standardize.py", "m")]


def st_clahe(app, fig, S):
    pp = S["pp"]
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1])
    show(fig.add_subplot(gs[0, 0]), pp["standardized"], "before (standardised grey)")
    show(fig.add_subplot(gs[0, 1]), pp["intermediate"], f"after CLAHE (clip {S['params']['clip']:g}, 8 x 8 tiles)")
    hist(fig.add_subplot(gs[1, 0]), pp["standardized"], pp["sector"], "#8a8a8a", "before")
    hist(fig.add_subplot(gs[1, 1]), pp["intermediate"], pp["sector"], BERRY, "after")
    return [("Point operation: every pixel gets a new grey value from a look-up table.\n\n",),
            ("CLAHE = histogram equalisation in 8 x 8 tiles. Each tile histogram is clipped at "
             "clip x (average count) and the excess is spread evenly, so noise is not over-amplified; "
             "the tile mappings are blended bilinearly.\n\n",),
            ("Histograms below are inside the scan sector: after CLAHE they spread over the full range "
             "(more contrast) while black fluid stays dark.\n",),
            ("\nTry the clip slider: 0 = off, high values = strong noisy contrast.\n",),
            ("code: preprocessing/point_ops.py  clahe_numpy / clahe_cv", "m")]


def st_lee(app, fig, S):
    pp, w = S["pp"], S["params"]["lee"]
    a1, a2, a3 = fig.subplots(1, 3)
    show(a1, pp["intermediate"], "before (after CLAHE)")
    show(a2, pp["final"], f"after Lee {w} x {w} (input of B)")
    a3.imshow(S["w_map"], cmap="magma", vmin=0, vmax=1)
    a3.set_title("Lee weight W (bright = kept)", fontsize=9)
    a3.axis("off")
    return [("Spatial filter for multiplicative speckle (Lee 1980):\n",),
            ("out = mean + W (I - mean)\nW = 1 - Cu^2 / Ci^2\n", "m"),
            (f"Ci^2 = local variance / mean^2 in a {w} x {w} window, Cu^2 = speckle level of the image "
             f"(here {S['cu2']:.3f}).\n\n",),
            ("Flat tissue: Ci^2 close to Cu^2, W near 0, the pixel becomes the local mean (smooth). "
             "Edges: Ci^2 much larger, W near 1, the pixel is kept. So walls of follicles survive.\n",),
            ("\nThis image (CLAHE 2.0 + Lee 7) is what the Experiment B network sees.\n",),
            ("code: preprocessing/speckle_filters.py  lee()", "m")]


def st_otsu(app, fig, S):
    ps, seg, (t1, t2) = S["ps"], S["seg"], S["thresholds"][:2]
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.1])
    show(fig.add_subplot(gs[0, 0]), ps["final"], f"segmentation input: CLAHE + Lee {S['params']['lee_seg']}")
    show(fig.add_subplot(gs[0, 1]), seg["mask_stages"]["threshold"], "darkest class = fluid candidates")
    ax = fig.add_subplot(gs[1, :])
    hist(ax, ps["final"], ps["sector"], "#8a8a8a", "")
    for t in (t1, t2):
        ax.axvline(t, color=BERRY, lw=2)
    ax.axvspan(0, t1, color=TEAL, alpha=0.15)
    ax.set_title(f"histogram inside the sector, thresholds t1 = {t1:.0f}, t2 = {t2:.0f}", fontsize=9)
    return [("Thresholding is done on a more strongly smoothed copy (Lee 15 x 15): for masks the "
             "shape matters, not the texture.\n\n",),
            ("3-class Otsu: choose t1 < t2 that maximise the between-class variance\n",),
            ("sigma_B^2 = sum_k w_k (mu_k - mu)^2\n", "m"),
            ("Three classes = fluid, tissue, bright echoes. Plain 2-class Otsu often puts fluid and dark "
             "tissue together; the darkest of 3 classes is a cleaner fluid mask.\n",),
            ("\ncode: segmentation/threshold.py  otsu_threshold / multiotsu", "m")]


def st_morph(app, fig, S):
    ms, r = S["seg"]["mask_stages"], S["params"]["open_r"]
    a1, a2, a3 = fig.subplots(1, 3)
    show(a1, ms["threshold"], "threshold")
    show(a2, ms["opened"], f"opening, disk r = {r}")
    show(a3, ms["filled"], "hole filling")
    removed = int(((ms["threshold"] > 0) & (ms["opened"] == 0)).sum())
    added = int(((ms["filled"] > 0) & (ms["closed"] == 0)).sum())
    return [("Opening = erosion then dilation with a disk. Specks smaller than the disk vanish, bigger "
             f"shapes come back with their size. Removed here: {removed} px.\n\n",),
            ("erosion:  min over the disk\ndilation: max over the disk\n", "m"),
            (f"\nHole filling closes bright echoes inside cysts so a cyst is one solid object "
             f"(added {added} px).\n",),
            ("\nNo closing: it would glue touching follicles together.\n",),
            ("code: segmentation/morphology.py  clean_mask", "m")]


def st_watershed(app, fig, S):
    seg, ps = S["seg"], S["ps"]
    a1, a2, a3 = fig.subplots(1, 3)
    if seg["dist"] is not None:
        a1.imshow(seg["dist"], cmap="viridis")
        ys, xs = np.nonzero(seg["markers"] > 0)
        a1.plot(xs, ys, ".", color="red", ms=2)
    a1.set_title("distance + markers (red)", fontsize=9)
    a1.axis("off")
    show(a2, color_labels(ps["standardized"], seg["labels_before_filter"]), "watershed regions")
    show(a3, color_labels(ps["standardized"], seg["labels"]),
         f"after filters: {S['feats']['n_objects']} objects")
    return [("Touching follicles are one blob in the mask. The watershed splits them:\n",),
            ("1. distance transform D: distance of each pixel to the background\n"
             "2. markers = peaks of log D higher than h = -log(1 - alpha)\n"
             "3. flood -D from the markers; where floods meet = dividing line\n", "m"),
            (f"\nalpha = {S['params']['alpha']:g}: a peak must be about {100 * S['params']['alpha']:.0f}% "
             "higher than the saddle to count, for small and large objects alike (scale free).\n",),
            ("Then objects touching the sector border (background, shadows) and objects < 30 px are "
             "removed.\n",),
            ("code: segmentation/watershed.py  markers_relative / split", "m")]


def st_edges(app, fig, S):
    a1, a2 = fig.subplots(1, 2)
    show(a1, S["seg"]["edges"], "Canny edge map")
    show(a2, edge_overlay(S), "edges on the image")
    return [("Edge detection (Canny):\n",),
            ("Gaussian blur -> Sobel gradient -> non-maximum suppression -> hysteresis\n"
             "thresholds = (1 -/+ 0.33) x median grey value\n", "m"),
            ("\nSpeckle creates many false edges, so edges alone cannot outline follicles; the region "
             "based Otsu + watershed path is used for the masks and edges are shown for the walls.\n",),
            ("code: segmentation/edges.py  canny_auto", "m")]


def st_features(app, fig, S):
    numbered(fig.add_subplot(111), S)
    f = S["feats"]
    t = [(f"{f['n_objects']} structures, {f['n_small']} follicle-sized.\n\n",)]
    for j, o in enumerate(sorted(S["objs"], key=lambda o: -o["area"])[:6], 1):
        t.append((f"#{j}  diam {o['rel_diameter']:.2f}  circ {o['circularity']:.2f}  "
                  f"solid {o['solidity']:.2f}  echo {o['echo_ratio']:.2f}\n", "m"))
    t += [("\ncircularity = 4 pi A / P^2 (1 = perfect circle)\nsolidity = A / convex hull area\n"
           "echo ratio = inside / surrounding tissue\n", "m"),
          ("\nThe full table is in the Features tab. code: features/geometry.py", "m")]
    return t


def st_cnn(app, fig, S):
    draw_cnn_panel(app, fig, S)
    t = [("The same network type is trained twice: on the RAW image (Experiment A) and on the "
          "PREPROCESSED image (Experiment B). Each bar is the mean of 3 networks (seeds 42, 43, 44).\n\n",),
         ("Grad-CAM colours where the network looked: red = high influence on the chosen class.\n\n",),
         ("Test set result: on clean scans A and B are about equal; on degraded scans B is clearly more "
          "robust (try low_contrast, severe).\n",),
         ("\ncode: models/infer.py, models/evaluate.py  GradCAM", "m")]
    return t


STAGES = [
    ("1  Input", st_input),
    ("2  Standardise", st_standard),
    ("3  CLAHE (point operation)", st_clahe),
    ("4  Lee filter (spatial filter)", st_lee),
    ("5  Otsu threshold", st_otsu),
    ("6  Morphology", st_morph),
    ("7  Watershed", st_watershed),
    ("8  Edges (Canny)", st_edges),
    ("9  Features", st_features),
    ("10  CNN: A vs B + Grad-CAM", st_cnn),
]


def main():
    try:                                   # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    root = tk.Tk()
    w, h = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{int(w * 0.92)}x{int(h * 0.86)}+{int(w * 0.04)}+{int(h * 0.03)}")
    root.minsize(1100, 700)
    DemoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
