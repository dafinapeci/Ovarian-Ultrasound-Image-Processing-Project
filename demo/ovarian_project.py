"""
OVARIAN ULTRASOUND PROJECT
DAFINA PECI 22118080094
CENG471 Image Processing, Gazi University, 2026 Fall

The file is split in parts for better understanding.

  PART 0  settings and small helpers
  PART 1  data: find duplicate images, make the train / val / test split
  PART 2  preprocessing: grey image, CLAHE, Lee speckle filter, test phantom
  PART 3  segmentation: Otsu threshold, morphology, watershed
  PART 4  features: size and shape of the dark objects
  PART 5  CNN: network inputs, the two networks, training, evaluation, Grad-CAM
  PART 6  robustness: make the image worse on purpose and test the networks again

The experiments that use these functions are in experiments.py
The step by step demo for the presentation is in demo.py
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import binomtest
from skimage.filters import threshold_multiotsu as skimage_multiotsu
from skimage.measure import label, regionprops
from skimage.metrics import structural_similarity
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold


# =====================================================================================
# PART 0  SETTINGS AND SMALL HELPERS
# =====================================================================================
# All the numbers I chose are here, at the top, so i can find them fast.

# folders
PROJECT = Path(__file__).resolve().parents[1]          # the main project folder
SPLIT_FOLDER = PROJECT / "data" / "splits"             # train.csv, val.csv, test.csv, all.csv
BORNA_FOLDER = PROJECT / "data" / "raw" / "borna"
KAGGLE_FOLDER = PROJECT / "data" / "raw" / "kaggle"
if not KAGGLE_FOLDER.exists():                         # else the dataset folder on the desktop
    KAGGLE_FOLDER = Path.home() / "Desktop" / "Ovarian-Ultrasound-Image-Dataset" / "Ovarian_US"
TRAINED_MODELS = PROJECT / "outputs" / "checkpoints"   # the models i trained for the report
RESULTS = PROJECT / "outputs"                          # the saved results of the report
TRAINED_RUNS = RESULTS / "phase5" / "runs"             # the predictions of the models
CACHE_FOLDER = RESULTS / "cache" / "phase5"            # ready made CNN input images
OUTPUT = PROJECT / "outputs" / "simple_version"        # the demo folder saves its new files here

SEED = 42

# the 5 classes. the order gives the number of the class
# (class name, source, folder name)
CLASSES = [
    ("Normal", "borna", "Normal"),
    ("PCOS", "borna", "PCO"),
    ("Simple Cyst", "kaggle", "simple_cyst"),
    ("Complex Cyst", "kaggle", "complex_cyst"),
    ("Dominant Follicle", "borna", "Dominant_Follicle"),
]
CLASS_NAMES = [c[0] for c in CLASSES]

# the full kaggle dataset, only used to check it for copies
KAGGLE_AUDIT_CLASSES = [
    ("Normal", "kaggle", "healthy"),
    ("PCOS", "kaggle", "poly_cyst"),
    ("Simple Cyst", "kaggle", "simple_cyst"),
    ("Complex Cyst", "kaggle", "complex_cyst"),
    ("Dominant Follicle", "kaggle", "dominant_follicle"),
]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]

# PART 1 settings: finding copies and the split
PHASH_SIZE = 16          # 16 x 16 block of the DCT, so the hash has 256 bits
PHASH_SMALL = 64         # the image is made 64 x 64 before the DCT
PHASH_MAX_BITS = 10      # two images are linked if at most 10 of 256 bits are different
ORB_MIN_INLIERS = 20     # two images are linked if at least 20 key points agree
TEST_PART = 0.15
VAL_PART = 0.15

# PART 2 settings: preprocessing
SIZE = 256               # every image becomes 256 x 256
CLAHE_CLIP = 2.0
CLAHE_TILES = 8          # 8 x 8 tiles, each 32 x 32 pixels
LEE_WINDOW = 7           # Lee filter window for the CNN input (keeps texture)
LEE_WINDOW_SEG = 15      # stronger Lee filter, only to make segmentation masks

# PART 3 settings: segmentation
# start values, used at the beginning of the phantom study (experiments.py)
SEG_START = {"threshold": "otsu", "block": 51, "c": 10.0, "open_r": 2, "close_r": 1, "fill": True,
             "watershed": "distance", "h": 1.5, "alpha": None, "smooth": 1.0,
             "remove_border": True, "max_border_frac": 0.0, "min_area": 30}
# final values, chosen with the phantom study and checked on training images
SEG_FINAL = {"threshold": "multiotsu", "block": 51, "c": 10.0, "open_r": 3, "close_r": 0, "fill": True,
             "watershed": "distance", "h": 1.5, "alpha": 0.1, "smooth": 1.0,
             "remove_border": True, "max_border_frac": 0.0, "min_area": 30}

# PART 5 settings: CNN
SEEDS = [42, 43, 44]
CNN_SIZE = 224
BATCH_SIZE = 32
# the input types. A = raw, B = preprocessed
VARIANTS = {
    "A_raw": {"kind": "raw"},
    "B_pre": {"kind": "pre"},
    "B_seg": {"kind": "seg"},
    "B_crop": {"kind": "pre", "geometry": "center_crop"},
    "B_he": {"kind": "pre", "point_op": "he"},
    "B_lee15": {"kind": "pre", "lee_window": 15},
}
MODEL_SETTINGS = {
    "resnet18": {"variants": ["A_raw", "B_pre", "B_seg", "B_crop", "B_he", "B_lee15"],
                 "lr": 3e-4, "weight_decay": 1e-4, "max_epochs": 20, "patience": 6, "min_epochs": 0},
    "smallcnn": {"variants": ["A_raw", "B_pre", "B_seg"],
                 "lr": 1e-3, "weight_decay": 1e-4, "max_epochs": 35, "patience": 8, "min_epochs": 15},
}

# the same 5 colors for the 5 classes in every figure
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def set_seed(seed):
    # fix all random number generators so the results are the same every time
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    # cv2.imread does not work with some windows paths (special letters)
    # so i read the bytes first and then decode them
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def image_path(rel_path):
    # "kaggle/simple_cyst/simple_0001.jpg" -> the real file on the computer
    source, rest = rel_path.split("/", 1)
    if source == "kaggle":
        return KAGGLE_FOLDER / rest
    return BORNA_FOLDER / rest


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path)


def load_split(name):
    # name = "train", "val", "test" or "all"
    return pd.read_csv(SPLIT_FOLDER / f"{name}.csv")


def test_scans():
    # the 94 test scans (one image for each group), always in the same order
    test = load_split("test")
    test = test[test["group_rep"]]
    return test.sort_values("rel_path").reset_index(drop=True)


# =====================================================================================
# PART 1  DATA: FIND COPIES AND MAKE THE SPLIT
# =====================================================================================
# Problem: the same scan can be in the dataset many times (copied, mirrored, moved,
# zoomed). If one copy is in training and another copy is in the test set, the test
# is not fair. The network just remembers the image. This is called data leakage.
# I find copies in 3 steps:
#   step 1  MD5      exactly the same file bytes
#   step 2  pHash    same picture after saving again or mirroring
#   step 3  ORB      same picture after moving, zooming or turning a little
# Then every group of copies goes to only ONE of train / val / test.

def list_images(classes):
    # one row for each image file
    rows = []
    for number, (name, source, folder) in enumerate(classes):
        if source == "kaggle":
            class_folder = KAGGLE_FOLDER / folder
        else:
            class_folder = BORNA_FOLDER / folder
        if not class_folder.exists():
            raise SystemExit(f"{class_folder} is missing. Only the images of the final dataset are here.\n"
                             "For this step, download the full Kaggle dataset (link in README.md).")
        for p in sorted(class_folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"rel_path": f"{source}/{folder}/{p.name}", "source": source,
                             "label": number, "class_name": name})
    return pd.DataFrame(rows)


def describe_image(path):
    # size, color and brightness of one image, and its MD5 code
    raw = Path(path).read_bytes()
    info = {"file_kb": len(raw) / 1024, "md5": hashlib.md5(raw).hexdigest()}
    img = read_image(path)
    if img is None:
        info["readable"] = False
        return info
    h, w = img.shape[:2]
    if img.ndim == 2:
        channels = 1
    else:
        channels = img.shape[2]
    info.update(readable=True, width=w, height=h, channels=channels, aspect=w / h)
    if channels >= 3:
        bgr = img[:, :, :3].astype(np.int16)
        # ultrasound is grey, so R, G and B are almost the same
        # a big difference between them means a colored mark on the image
        spread = bgr.max(axis=2) - bgr.min(axis=2)
        info["colored_pixel_frac"] = float((spread > 25).mean())
        gray = 0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]
    else:
        info["colored_pixel_frac"] = 0.0
        gray = img.astype(np.float32)
    info["mean_intensity"] = float(gray.mean())
    info["std_intensity"] = float(gray.std())
    info["dark_frac"] = float((gray < 10).mean())
    return info


def make_inventory(classes):
    table = list_images(classes)
    infos = []
    for i, rel in enumerate(table["rel_path"]):
        infos.append(describe_image(image_path(rel)))
        if i % 500 == 0:
            print(f"  reading images {i} / {len(table)}")
    return pd.concat([table, pd.DataFrame(infos)], axis=1)


# ---------- step 2: perceptual hash (pHash) ----------
# 1. make the image small (64 x 64). this removes the small details and noise
# 2. take the DCT (it splits the image into slow and fast changes)
# 3. keep the top left 16 x 16 block. these are the slow changes = the rough shape
# 4. bit = 1 if the number is bigger than the median, else 0. this gives 256 bits
# Two copies have almost the same bits. Two different images differ in about 128 bits.

def phash_bits(small):
    dct = cv2.dct(np.ascontiguousarray(small, dtype=np.float32))
    block = dct[:PHASH_SIZE, :PHASH_SIZE]
    return (block > np.median(block)).flatten()


def eight_versions(a):
    # the image, turned 90 / 180 / 270 degrees, and mirrored. 8 versions in total
    return [a,
            np.rot90(a, 1),
            np.rot90(a, 2),
            np.rot90(a, 3),
            np.fliplr(a),
            np.flipud(a),
            np.rot90(np.fliplr(a), 1),
            np.rot90(np.fliplr(a), 3)]


def image_hashes(path):
    # 8 hashes for one image (one for each version). result has shape 8 x 256
    img = read_image(path, cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(img, (PHASH_SMALL, PHASH_SMALL), interpolation=cv2.INTER_AREA).astype(np.float32)
    hashes = []
    for version in eight_versions(small):
        hashes.append(phash_bits(version))
    return np.array(hashes)


def hamming_matrix(all_hashes):
    # D[i, j] = number of different bits between image i and image j
    # i take the smallest number over the 8 versions of image i, so mirrored copies get ~0
    n = len(all_hashes)
    plain = all_hashes[:, 0, :]                   # the normal version of every image
    D = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        different = all_hashes[i][:, None, :] != plain[None, :, :]    # 8 x n x 256
        D[i] = different.sum(axis=2).min(axis=0)
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, 65535)                    # an image is not its own copy
    return D


# ---------- step 3: ORB key points + RANSAC ----------
# pHash fails when the copy is moved or zoomed, because it compares pixel by pixel.
# ORB finds corner points and describes each one with 256 bits.
# I match the points of two images and then RANSAC finds one move + zoom + turn that
# fits as many matches as possible. Those matches are the "inliers".
#   same scan moved:   tens or hundreds of inliers (even the speckle matches)
#   different scans:   only a few inliers by chance

def orb_points(gray):
    orb = cv2.ORB_create(nfeatures=800, fastThreshold=10)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    points = np.float32([k.pt for k in keypoints]).reshape(-1, 2)
    return points, descriptors


def orb_three_versions(path):
    # ORB can handle turning but not mirroring, so i also describe the 2 mirrors
    img = read_image(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    normal = orb_points(img)
    mirror_lr = orb_points(np.ascontiguousarray(np.fliplr(img)))
    mirror_ud = orb_points(np.ascontiguousarray(np.flipud(img)))
    return [normal, mirror_lr, mirror_ud]


def ransac_inliers(a, b):
    points_a, desc_a = a
    points_b, desc_b = b
    if desc_a is None or desc_b is None:
        return 0
    if len(desc_a) < 8 or len(desc_b) < 8:
        return 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(desc_a, desc_b, k=2)
    # ratio test: keep a match only if it is clearly better
    # than the second best match
    good = []
    for m in matches:
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
            good.append(m[0])
    if len(good) < 6:
        return 0
    src = points_a[[m.queryIdx for m in good]]
    dst = points_b[[m.trainIdx for m in good]]
    # RANSAC fits move + zoom + turn (4 numbers)
    # a point is an inlier if it lands within 4 px
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=4.0)
    if mask is None:
        return 0
    return int(mask.sum())


def orb_matrix(paths):
    # S[i, j] = inliers between image i and image j (or a mirror of j)
    # simple double loop. it is slow (some minutes) but easy to follow
    features = []
    for p in paths:
        features.append(orb_three_versions(p))
    n = len(paths)
    S = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            best = 0
            for version_of_j in features[j]:
                best = max(best, ransac_inliers(features[i][0], version_of_j))
            S[i, j] = best
            S[j, i] = best
        if i % 50 == 0:
            print(f"    ORB row {i} / {n}")
    return S


def groups_from_links(n, rows, cols):
    # images are dots, links are lines. a group = all dots that are connected
    # if A~B and B~C then A, B and C are one group (safe choice against leakage)
    graph = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(n, n))
    _, groups = connected_components(graph, directed=False)
    return groups


def cached(file, paths, make):
    # small helper: compute something once and keep it in a file
    file = Path(file)
    if file.exists():
        with np.load(file, allow_pickle=True) as z:
            if list(z["paths"]) == list(paths):
                return z["value"]
    value = make()
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file, value=value, paths=np.array(paths, dtype=object))
    return value


def find_groups(inventory, classes, tag):
    """The 3 steps. Returns (unique images with a group column, pHash matrix D, ORB matrices)."""
    # ----- step 1: MD5. keep the first copy of every file -----
    inv = inventory.copy()
    inv["file_index"] = inv["rel_path"].str.extract(r"_(\d+)\.\w+$")[0].astype(float)
    inv = inv.sort_values(["label", "file_index", "rel_path"])
    labels_per_md5 = inv.groupby("md5")["label"].transform("nunique")
    conflicts = inv[labels_per_md5 > 1]          # same file with 2 different labels (none found)
    inv = inv[labels_per_md5 == 1]
    inv["n_copies"] = inv.groupby("md5")["md5"].transform("size")
    unique = inv.drop_duplicates("md5", keep="first").reset_index(drop=True)
    paths = unique["rel_path"].tolist()

    # ----- step 2: pHash -----
    def make_hashes():
        out = []
        for i, p in enumerate(paths):
            out.append(image_hashes(image_path(p)))
            if i % 500 == 0:
                print(f"  pHash {i} / {len(paths)}")
        return np.array(out)
    all_hashes = cached(OUTPUT / "cache" / f"phash_{tag}.npz", paths, make_hashes)
    D = hamming_matrix(all_hashes)
    unique["hash_idx"] = np.arange(len(unique))
    unique["nn_hamming"] = D.min(axis=1)
    unique["phash_group"] = groups_from_links(len(unique), *np.nonzero(D <= PHASH_MAX_BITS))

    # ----- step 3: ORB, inside each class, on one image of every pHash group -----
    rows, cols = list(np.nonzero(D <= PHASH_MAX_BITS))
    rows, cols = [rows], [cols]
    orb = {}
    for number, part in unique.groupby("label", sort=True):
        reps = part.drop_duplicates("phash_group")
        rep_paths = reps["rel_path"].tolist()
        name, source, folder = classes[number]
        print(f"  ORB + RANSAC: {name} ({len(reps)} images)")
        S = cached(OUTPUT / "cache" / f"orb_{tag}_{folder}.npz", rep_paths,
                   lambda: orb_matrix([image_path(p) for p in rep_paths]))
        orb[number] = (rep_paths, S)
        a, b = np.nonzero(np.triu(S >= ORB_MIN_INLIERS, k=1))
        rows.append(reps.index.to_numpy()[a])
        cols.append(reps.index.to_numpy()[b])

    # ----- final group = connected parts of all links together -----
    unique["group"] = groups_from_links(len(unique), np.concatenate(rows), np.concatenate(cols))
    return unique, D, orb, conflicts


def split_by_groups(table):
    # StratifiedGroupKFold keeps a whole group in one part
    # AND keeps the class balance
    # first 7 parts -> 1 part is test (about 14 %)
    # then 6 parts of the rest -> 1 part is val (about 14 %)
    y = table["label"].to_numpy()
    g = table["group"].to_numpy()
    split = np.full(len(table), "train", dtype=object)

    k1 = max(2, round(1 / TEST_PART))
    folds = StratifiedGroupKFold(k1, shuffle=True, random_state=SEED)
    rest, test = next(folds.split(np.zeros(len(table)), y, g))
    split[test] = "test"

    k2 = max(2, round((1 - TEST_PART) / VAL_PART))
    folds2 = StratifiedGroupKFold(k2, shuffle=True, random_state=SEED)
    _, val = next(folds2.split(np.zeros(len(rest)), y[rest], g[rest]))
    split[rest[val]] = "val"
    return split


def check_no_leakage(table):
    # stop with an error if one group is in two parts
    parts_per_group = table.groupby("group")["split"].nunique()
    bad = parts_per_group[parts_per_group > 1]
    if len(bad) > 0:
        raise AssertionError(f"{len(bad)} groups are in more than one split")


# =====================================================================================
# PART 2  PREPROCESSING
# =====================================================================================
# The pipeline:
#   raw image -> grey -> remove coloured marks -> letterbox 256 -> scan area mask
#             -> CLAHE (clip 2, 8x8) -> Lee filter (7x7) -> outside the scan area = 0

# ---------- step 0: bring all images to the same format ----------

def to_gray(img):
    # Y = 0.299 R + 0.587 G + 0.114 B  (the eye sees green the most)
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def color_marks(img):
    # pixels where R, G, B are very different = coloured marks (calipers, text)
    if img.ndim == 2:
        return np.zeros(img.shape, np.uint8)
    bgr = img[:, :, :3].astype(np.int16)
    mask = ((bgr.max(axis=2) - bgr.min(axis=2)) > 25).astype(np.uint8) * 255
    # make the mask 1 pixel bigger to also cover the soft edges of the marks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(mask, kernel)


def remove_color_marks(img):
    gray = to_gray(img)
    mask = color_marks(img)
    # if more than 2 % is coloured it is a colour tint of the whole photo, not a mark
    # (the Normal images are phone photos of the screen with a blue tint)
    if mask.mean() / 255 > 0.02 or not mask.any():
        return gray, np.zeros_like(mask)
    # Telea inpainting fills the marked pixels from the border inwards
    return cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA), mask


def letterbox(gray, size=SIZE):
    # make the long side = 256, keep the shape, put it in the middle, fill the rest black
    h, w = gray.shape
    scale = size / max(h, w)
    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))
    if scale < 1:
        method = cv2.INTER_AREA     # average of the pixels, no aliasing when making smaller
    else:
        method = cv2.INTER_CUBIC
    small = cv2.resize(gray, (new_w, new_h), interpolation=method)
    out = np.zeros((size, size), np.uint8)
    valid = np.zeros((size, size), np.uint8)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    out[y0:y0 + new_h, x0:x0 + new_w] = small
    valid[y0:y0 + new_h, x0:x0 + new_w] = 255
    return out, valid


def scan_area_mask(gray):
    # the bright fan of the ultrasound, without the black background around it
    m = (cv2.GaussianBlur(gray, (5, 5), 0) > 8).astype(np.uint8)
    # closing fills the dark cysts inside the fan (they are almost black too)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    # keep only the biggest piece (removes text and logos outside the fan)
    n, parts, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.full_like(gray, 255)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (parts == biggest).astype(np.uint8)
    # fill the holes: draw the outside border of the piece, filled
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def center_crop(img):
    # biggest square in the middle (used only for the B_crop test, no black bars)
    h, w = img.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def standardize(img, inpaint=True, geometry="letterbox"):
    if geometry == "center_crop":
        img = center_crop(img)
    if inpaint:
        gray, marks = remove_color_marks(img)
    else:
        gray = to_gray(img)
        marks = np.zeros(img.shape[:2], np.uint8)
    boxed, valid = letterbox(gray)
    marks_boxed, _ = letterbox(marks)
    scan_area = cv2.bitwise_and(scan_area_mask(boxed), valid)
    return {"gray": boxed, "valid": valid, "sector": scan_area,
            "overlay": (marks_boxed > 0).astype(np.uint8) * 255}


# ---------- point operations: new pixel value depends only on the old pixel value ----------

def contrast_stretch(img, mask=None, low=1.0, high=99.0):
    # map the 1 % and 99 % values to 0 and 255
    if mask is not None and mask.any():
        values = img[mask > 0]
    else:
        values = img.ravel()
    a, b = np.percentile(values, [low, high])
    if b <= a:
        return img.copy()
    out = (img.astype(np.float32) - a) * (255.0 / (b - a))
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma(img, g):
    table = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(img, table)


def global_he(img):
    # histogram equalisation: one mapping for the whole image, T(r) = 255 * CDF(r)
    return cv2.equalizeHist(img)


def clahe_opencv(img, clip=CLAHE_CLIP, tiles=CLAHE_TILES):
    # the fast OpenCV version. the pipeline uses this one
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(img)


def clahe_own(img, clip=CLAHE_CLIP, tiles=CLAHE_TILES):
    """My own CLAHE, written step by step so i understand it. Gives the same result as OpenCV.
    1. cut the image in tiles x tiles pieces
    2. histogram of every piece
    3. CLIP the histogram at a limit, and share the extra counts over all 256 bins
       (the slope of the mapping = the histogram height, so the clip limits the contrast gain
        clip 2 means the contrast grows at most about 2 times. noise is not blown up)
    4. mapping of every piece: 255 * CDF
    5. every pixel mixes the mappings of the 4 nearest piece centres (bilinear)
       so there are no visible block edges
    """
    H, W = img.shape
    th = H // tiles
    tw = W // tiles
    area = th * tw
    # for clip 2 and 32 x 32 tiles the limit is 8 counts
    limit = max(int(clip * area / 256), 1)

    maps = np.zeros((tiles, tiles, 256), np.float32)
    for ty in range(tiles):
        for tx in range(tiles):
            piece = img[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw]
            hist = np.bincount(piece.ravel(), minlength=256)
            hist = hist.astype(np.int64)
            if clip > 0:
                extra = int(np.maximum(hist - limit, 0).sum())
                hist = np.minimum(hist, limit)
                hist = hist + extra // 256    # share evenly
                rest = extra % 256
                if rest > 0:                  # the rest: some bins
                    step = max(256 // rest, 1)
                    for k in range(rest):
                        hist[k * step] += 1
            cdf = np.cumsum(hist)
            maps[ty, tx] = np.clip(np.round(cdf * (255.0 / area)), 0, 255)

    out = np.zeros_like(img)
    for y in range(H):
        fy = y / th - 0.5           # position between the tile centres
        y1 = int(np.floor(fy))
        wy = fy - y1                         # weight of the lower tile
        y2 = min(max(y1 + 1, 0), tiles - 1)
        y1 = min(max(y1, 0), tiles - 1)
        for x in range(W):
            fx = x / tw - 0.5
            x1 = int(np.floor(fx))
            wx = fx - x1
            x2 = min(max(x1 + 1, 0), tiles - 1)
            x1 = min(max(x1, 0), tiles - 1)
            v = img[y, x]
            top_left = float(maps[y1, x1, v])
            top_right = float(maps[y1, x2, v])
            low_left = float(maps[y2, x1, v])
            low_right = float(maps[y2, x2, v])
            top = (1 - wx) * top_left + wx * top_right
            bottom = (1 - wx) * low_left + wx * low_right
            value = (1 - wy) * top + wy * bottom
            out[y, x] = min(max(round(value), 0), 255)
    return out


# ---------- speckle filters ----------
# Speckle: the grainy pattern of ultrasound. It is MULTIPLIED with the image:
#     g = f * n     (n has mean 1 and variance Cu^2)
# so bright tissue has more noise than dark tissue. A normal blur cannot see the
# difference between noise and an edge. An adaptive filter (Lee) can.

def gaussian(img, sigma=1.5):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def median(img, k=5):
    return cv2.medianBlur(img, k)


def bilateral(img, d=7, sigma_color=40, sigma_space=5):
    # weight = close in space AND close in grey value. pixels on the other side of an edge get ~0
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def nlm(img, h=10, template=7, search=21):
    # non local means: average pixels whose small patches look alike
    return cv2.fastNlMeansDenoising(img, None, h, template, search)


def local_mean_and_variance(g, win):
    # mean and variance in a win x win window. var = E[g^2] - E[g]^2
    # box filters are fast, the cost does not depend on the window size
    mean = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    return mean, np.maximum(mean_sq - mean * mean, 0)


def speckle_level(g, win=7):
    # estimate Cu^2 from the image itself
    # Ci^2 = var / mean^2 in each window. most windows are plain tissue, so the MEDIAN
    # of Ci^2 is the speckle level. black background is left out (mean <= 0.08)
    mean, var = local_mean_and_variance(g, win)
    ci2 = var / (mean * mean + 1e-6)
    tissue = mean > 0.08
    if tissue.any():
        return float(np.median(ci2[tissue]))
    return float(np.median(ci2))


def lee(img, win=LEE_WINDOW, cu2=None):
    """Lee filter (1980), my own code.
        new pixel = local mean + W * (pixel - local mean)
        W = 1 - Cu^2 / Ci^2      (between 0 and 1)
    plain tissue:  Ci^2 is about Cu^2  -> W is about 0 -> we take the mean (smoothing)
    edge:          Ci^2 is much bigger -> W is about 1 -> we keep the pixel (edge stays sharp)
    """
    g = img.astype(np.float32) / 255.0
    mean, var = local_mean_and_variance(g, win)
    ci2 = var / (mean * mean + 1e-6)
    if cu2 is None:
        cu2 = speckle_level(g, win)
    W = np.clip(1.0 - cu2 / (ci2 + 1e-6), 0.0, 1.0)
    out = mean + W * (g - mean)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def lee_weight_map(img, win=LEE_WINDOW):
    # only for the demo: shows W, where the filter smooths (dark) and where it keeps (bright)
    g = img.astype(np.float32) / 255.0
    mean, var = local_mean_and_variance(g, win)
    ci2 = var / (mean * mean + 1e-6)
    return np.clip(1.0 - speckle_level(g, win) / (ci2 + 1e-6), 0.0, 1.0)


def frost(img, win=5, damping=2.0):
    """Frost filter (1982), my own code. A weighted mean with weights exp(-K * Ci^2 * distance).
    plain tissue -> wide weights (smooth). edge -> weights only on the center pixel (keep)."""
    g = img.astype(np.float32) / 255.0
    mean, var = local_mean_and_variance(g, win)
    ci2 = var / (mean * mean + 1e-6)
    cu2 = speckle_level(g, win)
    k = damping * ci2 / (cu2 + 1e-6)
    r = win // 2
    padded = cv2.copyMakeBorder(g, r, r, r, r, cv2.BORDER_REFLECT)
    top = np.zeros_like(g)
    bottom = np.zeros_like(g)
    H, W = g.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            weight = np.exp(-k * np.hypot(dy, dx))
            top += weight * padded[r + dy:r + dy + H, r + dx:r + dx + W]
            bottom += weight
    return np.clip(top / bottom * 255.0 + 0.5, 0, 255).astype(np.uint8)


# the filters and the settings i tried (from too weak to too strong)
FILTERS = {
    "gaussian": (gaussian, [{"sigma": s} for s in (0.8, 1.5, 2.5, 3.5)]),
    "median": (median, [{"k": k} for k in (3, 5, 7, 9, 11)]),
    "bilateral": (bilateral, [{"d": d, "sigma_color": c, "sigma_space": d / 2}
                              for d in (7, 11) for c in (40, 80, 120, 180)]),
    "lee": (lee, [{"win": w} for w in (3, 5, 7, 9, 11, 13, 15, 17, 21, 25)]),
    "frost": (frost, [{"win": w, "damping": d} for w in (5, 7, 9) for d in (0.1, 0.25, 0.5, 1.0)]),
    "nlm": (nlm, [{"h": h} for h in (20, 35, 50, 70)]),
}


def preprocess(img, lee_window=LEE_WINDOW, point_op="clahe", geometry="letterbox",
               order="clahe_first", clip=CLAHE_CLIP, tiles=CLAHE_TILES, inpaint=True):
    """The full preprocessing. Returns every step, so i can show each one in the demo."""
    st = standardize(img, inpaint, geometry)
    g = st["gray"]

    def enhance(x):
        if point_op == "he":
            return global_he(x)
        if clip > 0:
            return clahe_opencv(x, clip, tiles)
        return x

    if order == "clahe_first":
        after_first = enhance(g)
        final = lee(after_first, win=lee_window)
    else:
        after_first = lee(g, win=lee_window)
        final = enhance(after_first)
    final = final.copy()
    final[st["sector"] == 0] = 0         # outside the scan area = black
    return {"standardized": g, "intermediate": after_first, "final": final,
            "sector": st["sector"], "valid": st["valid"], "overlay": st["overlay"]}


# ---------- image quality numbers ----------

def to_float(img):
    return img.astype(np.float64) / 255.0


def psnr(clean, img):
    # 10 * log10(1 / MSE). higher = closer to the clean image
    mse = ((to_float(clean) - to_float(img)) ** 2).mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(clean, img):
    # structural similarity (brightness, contrast and structure). 1 = the same
    return float(structural_similarity(clean, img, data_range=255))


def epi(clean, img):
    # edge preservation: correlation of the Laplacian (edges) of clean and filtered image
    a = cv2.Laplacian(to_float(clean), cv2.CV_64F, ksize=3)
    b = cv2.Laplacian(to_float(img), cv2.CV_64F, ksize=3)
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def cv_region(img, mask):
    # coefficient of variation = std / mean
    v = to_float(img)[mask > 0]
    return float(v.std() / (v.mean() + 1e-9))


def ssi(original, filtered, mask):
    # speckle suppression index. below 1 = less speckle
    return cv_region(filtered, mask) / (cv_region(original, mask) + 1e-9)


def mpi(original, filtered, mask):
    # mean preservation. about 1 = brightness did not change
    return float(to_float(filtered)[mask > 0].mean() / (to_float(original)[mask > 0].mean() + 1e-9))


def entropy(img, mask=None):
    if mask is not None:
        v = img[mask > 0]
    else:
        v = img.ravel()
    p = np.bincount(v, minlength=256) / max(v.size, 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def cnr(img, mask_a, mask_b):
    # contrast to noise ratio = |mean A - mean B| / sqrt(var A + var B)
    a = to_float(img)[mask_a > 0]
    b = to_float(img)[mask_b > 0]
    return float(abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var() + 1e-12))


def depth_unevenness(img, mask, bands=8, min_px=50):
    # cut the image in 8 horizontal bands (depth). how different is the mean brightness?
    # 0 = same brightness at every depth
    rows = np.array_split(np.arange(img.shape[0]), bands)
    means = []
    for r in rows:
        if (mask[r] > 0).sum() >= min_px:
            means.append(to_float(img)[r][mask[r] > 0].mean())
    means = np.array(means)
    if len(means) > 1:
        return float(means.std() / (means.mean() + 1e-9))
    return 0.0


def otsu_dice(img, cyst_mask, roi):
    # simple task test: Otsu threshold, dark part = cyst, compare with the true cysts (Dice)
    values = img[roi > 0]
    t, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pred = ((img <= t) & (roi > 0)).astype(np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    p = pred > 0
    g = cyst_mask > 0
    return float(2 * (p & g).sum() / (p.sum() + g.sum() + 1e-9))


# ---------- the phantom: a fake ovary where i know the truth ----------
# Real ultrasound has no clean version, so PSNR, SSIM and Dice cannot be measured on it.
# The phantom has a clean image AND the exact cyst masks.

def ellipse_mask(shape, center, axes, angle):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(center[0]), int(center[1])), (int(axes[0]), int(axes[1])), angle, 0, 360, 1, -1)
    return m.astype(bool)


def make_phantom(size=256, seed=0, attenuation=1.05):
    """Returns (clean image 0..1, cyst label map, ovary mask).
    background 0.30, ovary 0.45 with a bright border 0.75, 4 to 12 black cysts 0.03,
    one cyst cut in two by a bright line (hard case for the watershed), some bright dots,
    and the image gets darker with depth (like real ultrasound)."""
    rng = np.random.default_rng(seed)
    texture = cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), 12)
    texture = 0.06 * texture / (np.abs(texture).max() + 1e-6)
    f = 0.30 + texture

    c = (size / 2 + rng.uniform(-10, 10), size / 2 + rng.uniform(-10, 10))
    ax = (rng.uniform(0.33, 0.42) * size, rng.uniform(0.25, 0.33) * size)
    ang = rng.uniform(-20, 20)
    ovary = ellipse_mask(f.shape, c, ax, ang)
    border = ovary & ~ellipse_mask(f.shape, c, (ax[0] - 4, ax[1] - 4), ang)
    f[ovary] = 0.45 + texture[ovary]
    f[border] = 0.75

    labels = np.zeros((size, size), np.int32)
    inner = ellipse_mask(f.shape, c, (ax[0] - 10, ax[1] - 10), ang)
    taken = ~inner
    target = rng.integers(4, 13)
    k = 0
    for _ in range(400):            # try random cysts, keep the ones that do not touch
        if k >= target:
            break
        r = rng.uniform(5, 28)
        e = (r * rng.uniform(0.75, 1.0), r)
        p = (rng.uniform(0, size), rng.uniform(0, size))
        m = ellipse_mask(f.shape, p, e, rng.uniform(0, 180))
        grown = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        if m.sum() < 30 or (grown & taken).any():
            continue
        k += 1
        labels[m] = k
        taken |= grown

    # the biggest cyst gets a bright line through it -> 2 touching parts
    sizes = np.bincount(labels.ravel())[1:]
    if len(sizes) and sizes.max() > 600:
        big = int(np.argmax(sizes)) + 1
        ys, xs = np.nonzero(labels == big)
        cy = ys.mean()
        cx = xs.mean()
        line = np.zeros_like(labels, np.uint8)
        t = rng.uniform(0, np.pi)
        L = 60
        cv2.line(line, (int(cx - L * np.cos(t)), int(cy - L * np.sin(t))),
                 (int(cx + L * np.cos(t)), int(cy + L * np.sin(t))), 1, 2)
        wall = (line > 0) & (labels == big)
        labels[wall] = 0
        n, parts = cv2.connectedComponents((labels == big).astype(np.uint8), connectivity=4)
        for j in range(2, n):
            labels[parts == j] = labels.max() + 1
        f[wall] = 0.60

    f[labels > 0] = 0.03
    for _ in range(rng.integers(2, 6)):    # small bright dots
        ys, xs = np.nonzero(inner & (labels == 0))
        i = rng.integers(len(ys))
        cv2.circle(f, (int(xs[i]), int(ys[i])), 2, 0.9, -1)
    gain = rng.uniform(0.6, 1.0)
    depth = np.exp(-attenuation * np.arange(size) / size)[:, None]
    f = f * gain * depth
    return np.clip(f, 0, 1).astype(np.float32), labels, ovary


def add_speckle(clean, strength=1.0, sigma_axial=1.0, sigma_lateral=2.0, seed=0):
    """Real speckle model: many echoes with random phase add up, so the amplitude has a
    Rayleigh distribution (mean 1, CV about 0.52). The grains are wider than tall, so the
    random field is blurred more from side to side."""
    rng = np.random.default_rng(seed + 10_000)
    real = rng.normal(size=clean.shape).astype(np.float32)
    imag = rng.normal(size=clean.shape).astype(np.float32)
    real = cv2.GaussianBlur(real, (0, 0), sigmaX=sigma_lateral, sigmaY=sigma_axial)
    imag = cv2.GaussianBlur(imag, (0, 0), sigmaX=sigma_lateral, sigmaY=sigma_axial)
    envelope = np.sqrt(real ** 2 + imag ** 2)
    envelope /= envelope.mean()
    return np.clip(clean * (1 + strength * (envelope - 1)), 0, 1).astype(np.float32)


def to_u8(x):
    return np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)


def make_pcos_phantom(size=256, seed=0, attenuation=1.05):
    """PCOS like phantom: 10 to 18 small follicles in a ring ("string of pearls").
    Neighbours TOUCH or have only a 1 pixel wall, so a simple threshold joins them.
    This is the test for the watershed."""
    rng = np.random.default_rng(seed + 50_000)
    texture = cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), 12)
    texture = 0.06 * texture / (np.abs(texture).max() + 1e-6)
    f = 0.30 + texture
    c = np.array([size / 2 + rng.uniform(-8, 8), size / 2 + rng.uniform(-8, 8)])
    ax = (rng.uniform(0.32, 0.38) * size, rng.uniform(0.24, 0.30) * size)
    ang = rng.uniform(-20, 20)
    ovary = ellipse_mask(f.shape, c, ax, ang)
    border = ovary & ~ellipse_mask(f.shape, c, (ax[0] - 4, ax[1] - 4), ang)
    centre_part = ellipse_mask(f.shape, c, (ax[0] * 0.55, ax[1] * 0.55), ang)
    f[ovary] = 0.45 + texture[ovary]
    f[centre_part] = 0.58 + texture[centre_part]      # brighter centre (a PCOS sign)
    f[border] = 0.75

    # follicle centres on a ring at about 75 % of the ovary size
    ring_a = ax[0] * 0.74
    ring_b = ax[1] * 0.70
    th = np.deg2rad(ang)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    centres = []
    radii = []
    t = rng.uniform(0, 2 * np.pi)
    t_end = t + 2 * np.pi * rng.uniform(0.75, 0.95)    # leave a gap in the ring
    r_prev = None
    while t < t_end and len(centres) < 18:
        r = rng.uniform(4, 9)
        pos = c + rot @ np.array([ring_a * np.cos(t), ring_b * np.sin(t)])
        if r_prev is not None:
            gap = rng.uniform(-2.0, 1.0)      # below 0: they overlap (touch), 1: 1 px wall
            target = r_prev + r + gap
            while True:                       # walk along the ring until the distance is right
                t += 0.01
                pos = c + rot @ np.array([ring_a * np.cos(t), ring_b * np.sin(t)])
                if np.linalg.norm(pos - centres[-1]) >= target or t >= t_end:
                    break
            if t >= t_end:
                break
        centres.append(pos)
        radii.append(r)
        r_prev = r

    yy, xx = np.mgrid[0:size, 0:size]
    labels = np.zeros((size, size), np.int32)
    best = np.full((size, size), np.inf)
    for k, (p, r) in enumerate(zip(centres, radii), start=1):
        d = np.hypot(xx - p[0], yy - p[1])
        inside = (d <= r) & (d / r < best)    # where two overlap, the nearer centre wins
        labels[inside] = k
        best[inside] = (d / r)[inside]
    f[labels > 0] = 0.03
    gain = rng.uniform(0.6, 1.0)
    f = f * gain * np.exp(-attenuation * np.arange(size) / size)[:, None]
    return np.clip(f, 0, 1).astype(np.float32), labels, ovary


# =====================================================================================
# PART 3  SEGMENTATION
# =====================================================================================
# The pipeline (input = CLAHE + Lee 15x15 image, only inside the scan area):
#   1. 3 class Otsu threshold, keep the darkest class (= follicles and cysts)
#   2. opening with a disk of radius 3 (removes small dark speckle dots)
#   3. fill the holes
#   4. watershed on the distance map (splits touching follicles)
#   5. remove objects that touch the scan border, remove objects smaller than 30 px

# ---------- threshold ----------

def otsu_threshold(img, roi=None):
    """Otsu (1979), my own code.
    For every threshold t the histogram is cut in a dark class and a bright class.
    Otsu takes the t with the biggest BETWEEN class variance  w0 * w1 * (mean0 - mean1)^2
    This is the same as the smallest WITHIN class variance, because the total variance is fixed.
    Fast form with running sums:  (mean_total * P(t) - m(t))^2 / (P(t) * (1 - P(t)))"""
    if roi is not None:
        values = img[roi > 0]
    else:
        values = img.ravel()
    p = np.bincount(values, minlength=256).astype(np.float64)
    p = p / p.sum()
    P = np.cumsum(p)                    # share of pixels at or below t
    m = np.cumsum(p * np.arange(256))         # running mean
    mean_total = m[-1]
    best_t = 0
    best_value = -1.0
    for t in range(256):
        if P[t] <= 0 or P[t] >= 1:
            continue
        top = (mean_total * P[t] - m[t]) ** 2
        between = top / (P[t] * (1 - P[t]))
        if between > best_value:
            best_value = between
            best_t = t
    return best_t


def threshold_otsu(img, roi):
    t = otsu_threshold(img, roi)
    return (((img <= t) & (roi > 0)) * 255).astype(np.uint8)


def threshold_adaptive(img, roi, block=51, c=10):
    # a pixel is dark if it is c below the mean of its block x block neighbourhood
    m = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c)
    return cv2.bitwise_and(m, roi)


def threshold_multiotsu(img, roi, classes=3):
    # 3 classes: black (fluid), grey (tissue), bright (walls). keep the black one
    # (scikit-image function)
    values = img[roi > 0]
    t = skimage_multiotsu(values, classes=classes)[0]
    return (((img <= t) & (roi > 0)) * 255).astype(np.uint8)


THRESHOLDS = {"otsu": threshold_otsu, "adaptive": threshold_adaptive, "multiotsu": threshold_multiotsu}


# ---------- morphology ----------
#   erosion   = minimum over the disk: objects shrink, small things disappear
#   dilation  = maximum over the disk: objects grow, small gaps close
#   opening   = erosion then dilation: removes things smaller than the disk
#   closing   = dilation then erosion: fills gaps smaller than the disk
# I use opening. I do NOT use closing because it glued touching follicles together.

def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def erode_own(mask, r):
    # my own erosion: a pixel stays white only if the whole disk around it is white
    # (outside the image counts as white, same as OpenCV)
    se = disk(r) > 0
    padded = np.pad(mask > 0, r, constant_values=True)
    out = np.zeros(mask.shape, np.uint8)
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            window = padded[y:y + 2 * r + 1, x:x + 2 * r + 1]
            if np.all(window[se]):
                out[y, x] = 255
    return out


def dilate_own(mask, r):
    # my own dilation: a pixel becomes white if any pixel in the disk around it is white
    se = disk(r) > 0
    padded = np.pad(mask > 0, r, constant_values=False)
    out = np.zeros(mask.shape, np.uint8)
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            window = padded[y:y + 2 * r + 1, x:x + 2 * r + 1]
            if np.any(window[se]):
                out[y, x] = 255
    return out


def fill_holes(mask):
    # draw the outside border of every object, filled. bright dots inside a cyst are gone
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


def clean_mask(mask, open_r, close_r, fill):
    steps = {"threshold": mask}
    x = mask
    if open_r > 0:
        x = cv2.morphologyEx(x, cv2.MORPH_OPEN, disk(open_r))
    steps["opened"] = x
    if close_r > 0:
        x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, disk(close_r))
    steps["closed"] = x
    if fill:
        x = fill_holes(x)
    steps["filled"] = x
    return steps


def remove_bad_objects(labels, roi, min_area=30, remove_border=True, margin=3, max_border_frac=0.0):
    """After the watershed, look at each object one by one:
    - border rule: a real cyst has tissue all around it. a dark object that touches the
      border of the scan area is background or shadow, so it is removed.
      I do it AFTER the watershed: in real images a cyst is often joined to dark lines that
      go to the border. The watershed cuts the line away first, so only the line is removed.
    - area rule: objects smaller than 30 px are speckle."""
    out = labels.copy()
    if remove_border and out.max() > 0:
        # border band = scan area pixels within 3 px of its edge
        # borderValue=0 so the edge of the whole image also counts (bug i found on Normal photos)
        eroded = cv2.erode(roi, disk(margin), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        band = (roi > 0) & (eroded == 0)
        lab32 = out.astype(np.float32)
        outline = (cv2.erode(lab32, np.ones((3, 3), np.uint8)) != lab32) & (out > 0)
        n_outline = np.bincount(out[outline], minlength=out.max() + 1)
        n_on_band = np.bincount(out[outline & band], minlength=out.max() + 1)
        if max_border_frac > 0:
            frac = n_on_band / np.maximum(n_outline, 1)
            bad = np.nonzero(frac > max_border_frac)[0]
        else:
            bad = np.nonzero(n_on_band > 0)[0]
            bad = np.union1d(bad, np.unique(out[band]))
        out[np.isin(out, bad[bad > 0])] = 0
    if min_area > 0 and out.max() > 0:
        areas = np.bincount(out.ravel())
        small = np.nonzero(areas < min_area)[0]
        out[np.isin(out, small[small > 0])] = 0
    return out


# ---------- watershed ----------
# Think of the image as a landscape and fill it with water from some starting points
# (markers). Where water from 2 markers meets, we build a wall. The walls are the borders.
# Landscape = minus the distance map. The distance map gives every pixel its distance to the
# background. So a round follicle is a hill, its height is its radius. Two touching follicles
# are two hills with a low "neck" between them. The water meets at the neck.

def distance_map(mask, smooth=1.0):
    d = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    if smooth > 0:
        d = cv2.GaussianBlur(d, (0, 0), smooth)
    return d


def markers_fixed_h(dist, h):
    # a hill is a marker only if it is at least h higher than the neck to a higher hill
    # (scikit-image h_maxima)
    peaks = h_maxima(dist, h) > 0
    return label(peaks, connectivity=2)


def markers_scale_free(dist, alpha):
    """My own idea: markers that work for small AND big objects.
    A fixed h does not work for a 5 px follicle and a 40 px cyst at the same time.
    What i want: split if the neck w is narrower than (1 - alpha) * radius r of the hill.
        w <= (1 - alpha) * r
    take the log of both sides:
        log r - log w >= -log(1 - alpha)
    so it is just h_maxima on log(distance) with h = -log(1 - alpha).
    alpha = 0.1 -> h = 0.105 -> split if the neck is narrower than 90 % of the radius."""
    inside = dist > 0
    floor = np.log(0.5)
    log_d = np.full(dist.shape, floor - 1.0, np.float64)
    log_d[inside] = np.log(np.maximum(dist[inside], 0.5))
    peaks = h_maxima(log_d, -np.log(1.0 - alpha)) > 0
    return label(peaks & inside, connectivity=2)


def sobel_strength(img, blur=1.0):
    g = img.astype(np.float32)
    if blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), blur)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def watershed_split(mask, img, method="distance", h=1.5, smooth=1.0, alpha=None):
    inside = mask > 0
    if method == "none" or not inside.any():
        return {"labels": label(inside, connectivity=2), "dist": None, "markers": None}
    dist = distance_map(mask, smooth)
    if alpha:
        markers = markers_scale_free(dist, alpha)
    else:
        markers = markers_fixed_h(dist, h)
    # every piece of the mask needs at least one marker (tiny pieces can have none)
    pieces = label(inside, connectivity=2)
    missing = np.setdiff1d(np.unique(pieces[inside]), np.unique(pieces[markers > 0]))
    next_id = markers.max() + 1
    for piece in missing:
        ys, xs = np.nonzero(pieces == piece)
        top = np.argmax(dist[ys, xs])
        markers[ys[top], xs[top]] = next_id
        next_id += 1
    if method == "distance":
        landscape = -dist
    else:
        landscape = sobel_strength(img, 1.0)
    labels = watershed(landscape, markers, mask=inside)       # the flooding is scikit-image
    return {"labels": labels, "dist": dist, "markers": markers}


def canny_auto(img, mask=None, s=0.33, blur=1.4):
    # Canny edges. thresholds come from the median grey value: low = 0.67 median, high = 1.33 median
    g = cv2.GaussianBlur(img, (0, 0), blur) if blur > 0 else img
    if mask is not None and mask.any():
        values = g[mask > 0]
    else:
        values = g.ravel()
    med = float(np.median(values))
    low = max(0, (1 - s) * med)
    high = min(255, (1 + s) * med)
    high = max(high, low + 10)
    edges = cv2.Canny(g, low, high, L2gradient=True)
    if mask is not None:
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        edges[inner == 0] = 0
    return edges


def segment(img, roi, settings=None):
    """The whole segmentation. Returns every step (for figures and the demo)."""
    s = dict(SEG_FINAL)
    if settings:
        s.update(settings)
    if s["threshold"] == "adaptive":
        binary = threshold_adaptive(img, roi, s["block"], s["c"])
    else:
        binary = THRESHOLDS[s["threshold"]](img, roi)
    steps = clean_mask(binary, s["open_r"], s["close_r"], s["fill"])
    ws = watershed_split(steps["filled"], img, s["watershed"], s["h"], s["smooth"], s["alpha"])
    labels = remove_bad_objects(ws["labels"], roi, s["min_area"], s["remove_border"],
                                max_border_frac=s["max_border_frac"])
    steps["final"] = ((labels > 0) * 255).astype(np.uint8)
    return {"mask_stages": steps, "labels_before_filter": ws["labels"], "labels": labels,
            "dist": ws["dist"], "markers": ws["markers"], "edges": canny_auto(img, roi)}


def phantom_roi(ovary):
    return (ovary > 0).astype(np.uint8) * 255


# ---------- segmentation scores (only on phantoms, real images have no truth) ----------

def dice(pred, truth):
    p = pred > 0
    g = truth > 0
    total = p.sum() + g.sum()
    if total == 0:
        return 1.0
    return float(2 * (p & g).sum() / total)


def object_scores(pred_labels, true_labels, need_iou=0.5):
    """Objects match if they overlap with IoU >= 0.5. Then
    precision, recall and F1 over objects, count error, merges (2 true objects in one
    found object = under segmentation) and splits (1 true object cut in 2 = over segmentation)."""
    pred_ids = [i for i in np.unique(pred_labels) if i > 0]
    true_ids = [i for i in np.unique(true_labels) if i > 0]
    overlap = {}
    both = (pred_labels > 0) & (true_labels > 0)
    for a, b in zip(pred_labels[both], true_labels[both]):
        overlap[(a, b)] = overlap.get((a, b), 0) + 1
    pred_area = {i: int((pred_labels == i).sum()) for i in pred_ids}
    true_area = {j: int((true_labels == j).sum()) for j in true_ids}
    matched = 0
    for (a, b), n in overlap.items():
        if n / (pred_area[a] + true_area[b] - n) >= need_iou:
            matched += 1
    false_pos = len(pred_ids) - matched
    false_neg = len(true_ids) - matched
    precision = matched / (matched + false_pos) if pred_ids else 1.0
    recall = matched / (matched + false_neg) if true_ids else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    merges = 0
    for a in pred_ids:
        covered = [b for (x, b), n in overlap.items() if x == a and n >= 0.5 * true_area[b]]
        if len(covered) >= 2:
            merges += 1
    splits = 0
    for b in true_ids:
        covering = [a for (a, y), n in overlap.items() if y == b and n >= 0.25 * true_area[b]]
        if len(covering) >= 2:
            splits += 1
    return {"obj_precision": precision, "obj_recall": recall, "obj_f1": f1,
            "n_pred": len(pred_ids), "n_true": len(true_ids),
            "count_err": abs(len(pred_ids) - len(true_ids)), "merges": merges, "splits": splits}


def boundary_f1(pred_edges, true_edges, tol=2):
    # an edge pixel is right if a true edge is within 2 px
    p = pred_edges > 0
    g = true_edges > 0
    if not p.any() or not g.any():
        return {"b_precision": 0.0, "b_recall": 0.0, "b_f1": 0.0}
    dist_to_true = cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_pred = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 3)
    precision = float((dist_to_true[p] <= tol).mean())
    recall = float((dist_to_pred[g] <= tol).mean())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"b_precision": precision, "b_recall": recall, "b_f1": f1}


def label_borders(lab):
    k = np.ones((3, 3), np.uint8)
    lab32 = lab.astype(np.float32)
    return ((cv2.dilate(lab32, k) != cv2.erode(lab32, k)) * 255).astype(np.uint8)


# =====================================================================================
# PART 4  FEATURES
# =====================================================================================
# For every dark object i measure size, shape and how dark it is inside.
# I keep 2 lists:
#   ANATOMY  = about the body (number of follicles, size, shape, echo)
#   NUISANCE = about HOW the image was taken (black bars, image shape, brightness)
#              these are NOT medical. I use them only to test if the source gives away the class

ANATOMY = ["n_objects", "n_small", "dark_area_frac", "largest_area_frac", "largest_rel_diameter",
           "largest_circularity", "largest_solidity", "largest_eccentricity", "largest_echo_ratio",
           "largest_internal_cv", "median_rel_diameter", "cv_rel_diameter", "mean_circularity",
           "mean_echo_ratio"]
NUISANCE = ["pad_frac", "sector_frac", "sector_mean", "sector_std", "aspect_hw"]
SMALL_OBJECT = 0.10     # "follicle size" = smaller than 10 % of the scan area diameter


def circularity(area, perimeter):
    # 4 * pi * A / P^2 = 1 for a perfect circle, smaller for long or rough shapes
    if perimeter > 0:
        return float(4 * np.pi * area / perimeter ** 2)
    return np.nan


def object_features(labels, gray, sector):
    """One row for every object.
    I use the CROFTON perimeter: the normal pixel perimeter is wrong for small objects
    (a small circle got circularity 1.56, which is impossible). Crofton is close to 1."""
    sector_diameter = np.sqrt(4 * (sector > 0).sum() / np.pi) or 1.0
    all_objects = (labels > 0).astype(np.uint8)
    near_objects = cv2.dilate(all_objects, disk(3))
    rows = []
    for rp in regionprops(labels, intensity_image=gray):
        m = (labels == rp.label).astype(np.uint8)
        # ring of tissue 3 to 9 px around the object (not outside the scan, not near other objects)
        ring = (cv2.dilate(m, disk(9)) > 0) & (cv2.dilate(m, disk(3)) == 0) & (sector > 0) & (near_objects == 0)
        inside = gray[m > 0].astype(np.float64)
        ring_mean = float(gray[ring].mean()) if ring.any() else np.nan
        inside_mean = float(inside.mean())
        rows.append({
            "label": rp.label,
            "area": float(rp.area),
            "perimeter": float(rp.perimeter),
            "perimeter_crofton": float(rp.perimeter_crofton),
            "circularity": circularity(rp.area, rp.perimeter_crofton),
            "eccentricity": float(rp.eccentricity),
            "solidity": float(rp.solidity),                  # area / area of the convex hull
            "extent": float(rp.extent),
            "eq_diameter": float(rp.equivalent_diameter_area),
            "rel_diameter": float(rp.equivalent_diameter_area / sector_diameter),   # no mm scale
            "major_axis": float(rp.axis_major_length),
            "minor_axis": float(rp.axis_minor_length),
            "aspect": float(rp.axis_minor_length / rp.axis_major_length) if rp.axis_major_length else np.nan,
            "mean_in": inside_mean,
            # echo ratio: inside / ring. about 0 = black fluid (simple cyst, follicle)
            "echo_ratio": inside_mean / ring_mean if ring_mean and ring_mean > 0 else np.nan,
            "internal_cv": float(inside.std() / inside_mean) if inside_mean > 0 else np.nan,
            "cy": float(rp.centroid[0]),
            "cx": float(rp.centroid[1]),
        })
    return rows


def image_features(objects, sector, valid, gray, raw_shape):
    sector_area = max(int((sector > 0).sum()), 1)
    f = {
        # nuisance (how the image was taken)
        "pad_frac": float(1 - (valid > 0).mean()),
        "sector_frac": float(sector_area / sector.size),
        "sector_mean": float(gray[sector > 0].mean()) if sector_area > 1 else np.nan,
        "sector_std": float(gray[sector > 0].std()) if sector_area > 1 else np.nan,
        "aspect_hw": float(raw_shape[0] / raw_shape[1]),
        # anatomy
        "n_objects": len(objects),
        "n_small": sum(o["rel_diameter"] < SMALL_OBJECT for o in objects),
        "dark_area_frac": float(sum(o["area"] for o in objects) / sector_area),
    }
    if objects:
        big = max(objects, key=lambda o: o["area"])
        rel = np.array([o["rel_diameter"] for o in objects])
        areas = np.array([o["area"] for o in objects])
        f["largest_area_frac"] = big["area"] / sector_area
        f["largest_rel_diameter"] = big["rel_diameter"]
        f["largest_circularity"] = big["circularity"]
        f["largest_solidity"] = big["solidity"]
        f["largest_eccentricity"] = big["eccentricity"]
        f["largest_echo_ratio"] = big["echo_ratio"]
        f["largest_internal_cv"] = big["internal_cv"]
        f["median_rel_diameter"] = float(np.median(rel))
        f["cv_rel_diameter"] = float(rel.std() / rel.mean()) if len(rel) > 1 else 0.0
        f["mean_circularity"] = float(np.average([o["circularity"] for o in objects], weights=areas))
        f["mean_echo_ratio"] = float(np.nanmean([o["echo_ratio"] for o in objects]))
    else:
        # nothing found: size numbers are 0, shape numbers are unknown
        for k in ["largest_area_frac", "largest_rel_diameter", "median_rel_diameter", "cv_rel_diameter"]:
            f[k] = 0.0
        for k in ["largest_circularity", "largest_solidity", "largest_eccentricity",
                  "largest_echo_ratio", "largest_internal_cv", "mean_circularity", "mean_echo_ratio"]:
            f[k] = np.nan
    return f


def features_of_image(raw):
    # everything for one image: preprocess (Lee 15) -> segment -> features
    pp = preprocess(raw, lee_window=LEE_WINDOW_SEG)
    labels = segment(pp["final"], pp["sector"])["labels"]
    objects = object_features(labels, pp["standardized"], pp["sector"])
    return objects, image_features(objects, pp["sector"], pp["valid"], pp["standardized"], raw.shape[:2])


# =====================================================================================
# PART 5  CNN
# =====================================================================================
# Experiment A: the network gets the RAW image (only grey + letterbox)
# Experiment B: the network gets the PREPROCESSED image (CLAHE + Lee)
# Everything else is the same. So any difference comes from the preprocessing.
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
# torchvision can be blocked by Windows (Smart App Control blocks its _C.pyd file).
# then the same ResNet-18 and resize written in plain PyTorch are used instead,
# see src/ovarian/models/tv_compat.py (checked: same results on all test scans)
try:
    from torchvision.models import ResNet18_Weights, resnet18
    from torchvision.transforms import v2 as T
except (ImportError, OSError, RuntimeError):
    sys.path.insert(0, str(PROJECT / "src"))
    from ovarian.models.tv_compat import T, ResNet18_Weights, resnet18

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_input(raw, variant):
    """One 256 x 256 x 3 network input.
      A_raw: [grey, grey, grey]   grey + letterbox only
      B_pre: [pre, pre, pre]      CLAHE + Lee 7
      B_seg: [pre, pre, mask]     the third channel is the segmentation mask
    3 channels because ResNet was pretrained on colour images."""
    spec = VARIANTS[variant]
    geometry = spec.get("geometry", "letterbox")
    if spec["kind"] == "raw":
        g = standardize(raw, inpaint=False, geometry=geometry)["gray"]
        return np.dstack([g, g, g])
    pre = preprocess(raw, lee_window=spec.get("lee_window", LEE_WINDOW),
                     point_op=spec.get("point_op", "clahe"), geometry=geometry)["final"]
    if spec["kind"] == "pre":
        return np.dstack([pre, pre, pre])
    # B_seg
    pp = preprocess(raw, lee_window=LEE_WINDOW_SEG, geometry=geometry)
    mask = ((segment(pp["final"], pp["sector"])["labels"] > 0) * 255).astype(np.uint8)
    return np.dstack([pre, pre, mask])


def cache_file(variant, rel_path):
    # every input is made once and saved as png, so all networks see the same pixels
    name = rel_path.replace("/", "__").rsplit(".", 1)[0] + ".png"
    return CACHE_FOLDER / variant / name


class UltrasoundImages(Dataset):
    """Gives (image tensor, label, row number) to PyTorch."""

    def __init__(self, table, variant, train):
        self.table = table.reset_index(drop=True)
        self.files = [cache_file(variant, p) for p in self.table["rel_path"]]
        self.labels = self.table["label"].to_numpy()
        self.has_mask = VARIANTS[variant]["kind"] == "seg"
        steps = [T.Resize((CNN_SIZE, CNN_SIZE), antialias=True)]
        if train:
            # small, realistic changes: mirror, turn 10 degrees, move 5 %, zoom 0.9 to 1.1
            # no up down flip, because depth is always down in ultrasound
            steps.append(T.RandomHorizontalFlip(0.5))
            steps.append(T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)))
        self.geometry = T.Compose(steps)
        self.train = train
        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        img = cv2.imread(str(self.files[i]), cv2.IMREAD_COLOR)[:, :, ::-1].copy()   # BGR -> RGB
        x = torch.from_numpy(img).permute(2, 0, 1)
        x = self.geometry(x).float() / 255.0
        if self.train:
            # brightness and contrast +-10 %, not on the mask channel
            a = 1 + (torch.rand(1) - 0.5) * 0.2
            b = (torch.rand(1) - 0.5) * 0.2
            n = 2 if self.has_mask else 3
            x[:n] = ((x[:n] - 0.5) * a + 0.5 + b).clamp(0, 1)
        return self.normalize(x), int(self.labels[i]), i


class SmallCNN(nn.Module):
    """My own small network, trained from zero (no pretrained weights). About 0.4 million weights.
      start:  conv 5x5, step 2 (224 -> 112), batch norm, ReLU
      4 x:    conv 3x3, batch norm, ReLU, max pool (112 -> 56 -> 28 -> 14 -> 7)
              32, 64, 128, 256 channels
      end:    global average pool, dropout 0.3, linear 256 -> 5
    Batch norm helps to train from zero. Global average pooling keeps the model small."""

    def __init__(self, n_classes=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


def make_model(name, pretrained=True):
    if name == "resnet18":
        # ResNet-18 with ImageNet weights (NOT my code, it comes from torchvision)
        # only the last layer is new: 512 -> 5 classes. all layers are trained
        if pretrained:
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        return model
    return SmallCNN(len(CLASS_NAMES))


def gradcam_layer(model, name):
    # the last conv block, Grad-CAM looks at it
    if name == "resnet18":
        return model.layer4
    return model.features[-2]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs = []
    rows = []
    loss_sum = 0.0
    count = 0
    for x, y, i in loader:
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        count += len(y)
        probs.append(torch.softmax(logits, 1).numpy())
        rows.append(i.numpy())
    return np.concatenate(probs), np.concatenate(rows), loss_sum / max(count, 1)


def train_one(model_name, variant, seed, max_epochs=None):
    """Train one network on one input type with one seed.
    - loss: cross entropy with class weights N / (5 * n_class). Normal has only 29 training
      images, without weights the network could just ignore it
    - AdamW optimizer and cosine learning rate (big steps first, small steps at the end)
    - after every epoch: macro F1 on the VALIDATION scans. the best epoch is saved
    - stop if there is no better epoch for `patience` epochs, but never before `min_epochs`
    The test set is NOT used here. Saves into outputs/simple_version (not over the real results)."""
    s = MODEL_SETTINGS[model_name]
    epochs = max_epochs or s["max_epochs"]
    run = f"{model_name}_{variant}_s{seed}"
    out = OUTPUT / "phase5" / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT / "checkpoints" / f"{run}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)

    train = load_split("train")
    val = load_split("val")
    val = val[val["group_rep"]]
    test = load_split("test")
    train_data = UltrasoundImages(train, variant, train=True)
    val_data = UltrasoundImages(val, variant, train=False)
    test_data = UltrasoundImages(test, variant, train=False)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=0)

    counts = np.bincount(train_data.labels, minlength=len(CLASS_NAMES))
    weights = len(train_data) / (len(CLASS_NAMES) * counts)
    weights = torch.tensor(weights, dtype=torch.float32)
    model = make_model(model_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=s["lr"],
                                  weight_decay=s["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=s["max_epochs"])
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    history = []
    best = -1.0
    best_epoch = -1
    wait = 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_total = 0.0
        right = 0
        seen = 0
        for x, y, _ in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(y)
            right += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        scheduler.step()
        probs, rows, val_loss = predict(model, val_loader)
        y_val = val_data.labels[rows]
        val_f1 = f1_score(y_val, probs.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": loss_total / seen, "train_acc": right / seen,
                        "val_loss": val_loss, "val_acc": float((probs.argmax(1) == y_val).mean()),
                        "val_macro_f1": val_f1, "lr": scheduler.get_last_lr()[0],
                        "sec": time.perf_counter() - t0})
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"{run} epoch {epoch:2d}  train loss {loss_total / seen:.3f} | val macro F1 {val_f1:.3f}")
        if val_f1 > best:
            best = val_f1
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            wait += 1
            if wait >= s["patience"] and epoch >= s["min_epochs"]:
                break

    # load the best epoch and save its predictions
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    for name, data, loader in (("val", val_data, val_loader), ("test", test_data, test_loader)):
        probs, rows, _ = predict(model, loader)
        d = data.table.iloc[rows][["rel_path", "source", "label", "class_name", "group", "group_rep"]].copy()
        for k in range(len(CLASS_NAMES)):
            d[f"p{k}"] = probs[:, k]
        d["pred"] = probs.argmax(1)
        d.to_csv(out / f"pred_{name}.csv", index=False)
    meta = {"model": model_name, "variant": variant, "seed": seed, "best_epoch": best_epoch,
            "best_val_macro_f1": best, "epochs_run": len(history),
            "minutes": (time.perf_counter() - start) / 60, "class_weights": weights.tolist()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


# ---------- evaluation ----------

def scores(y, pred, labels=None):
    if labels is None:
        labels = np.unique(np.concatenate([y, pred]))
    return {"accuracy": float((y == pred).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            # macro F1 = mean of the F1 of every class. every class counts the same
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0))}


def per_class(y, pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=range(len(CLASS_NAMES)), zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def mcnemar(y, pred_a, pred_b):
    """McNemar test: A and B on the SAME scans. Only scans where they disagree matter.
    b = A right and B wrong, c = A wrong and B right. If A and B are equally good,
    b follows Binomial(b + c, 0.5)."""
    a_right = pred_a == y
    b_right = pred_b == y
    b = int((a_right & ~b_right).sum())
    c = int((~a_right & b_right).sum())
    if b + c == 0:
        p = 1.0
    else:
        p = binomtest(b, b + c, 0.5).pvalue
    return {"A_right_B_wrong": b, "A_wrong_B_right": c,
            "p_mcnemar": float(p)}


def bootstrap_difference(y, pred_a, pred_b, n=2000, seed=0):
    """Macro F1 of B minus macro F1 of A, with a 95 % interval.
    Pick the test scans again with replacement 2000 times. If 0 is inside the interval,
    there is no proof of a difference."""
    rng = np.random.default_rng(seed)
    labels = list(range(len(CLASS_NAMES)))
    real = (f1_score(y, pred_b, labels=labels, average="macro", zero_division=0)
            - f1_score(y, pred_a, labels=labels, average="macro", zero_division=0))
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        fb = f1_score(y[idx], pred_b[idx], labels=labels, average="macro", zero_division=0)
        fa = f1_score(y[idx], pred_a[idx], labels=labels, average="macro", zero_division=0)
        diffs.append(fb - fa)
    diffs = np.array(diffs)
    return {"delta_macro_f1": float(real), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975)), "p_boot_le0": float((diffs <= 0).mean())}


class GradCAM:
    """Grad-CAM (Selvaraju 2017), my own code.
    1. run the image, keep the maps of the last conv block (A_k)
    2. go back from the score of the class, keep the gradients
    3. weight of each map = mean of its gradient
    4. heat map = ReLU(sum of weight * map), made as big as the image
    It shows which pixels pushed the network to that class."""

    def __init__(self, model, layer):
        self.model = model.eval()
        self.maps = None
        self.grads = None
        layer.register_forward_hook(self.keep_maps)

    def keep_maps(self, module, inputs, output):
        self.maps = output
        output.register_hook(self.keep_grads)

    def keep_grads(self, grad):
        self.grads = grad

    def __call__(self, x, class_number=None):
        self.model.zero_grad()
        logits = self.model(x)
        if class_number is None:
            class_number = int(logits.argmax(1))
        logits[0, class_number].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.maps).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        return cam / (cam.max() + 1e-12), class_number


# ---------- using the trained models ----------

def to_tensor(rgb):
    # 256 x 256 x 3 image -> 1 x 3 x 224 x 224 tensor (same as the test loader)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
    x = T.Resize((CNN_SIZE, CNN_SIZE), antialias=True)(x).float() / 255.0
    return T.Normalize(IMAGENET_MEAN, IMAGENET_STD)(x)[None]


def have_models(model_name, variant, seeds=None):
    # the biggest model files are not in this folder (see README.md)
    return all((TRAINED_MODELS / f"{model_name}_{variant}_s{s}.pt").exists() for s in seeds or SEEDS)


def load_models(model_name, variant, seeds=None):
    # the 3 trained networks (one per seed) of one input type
    models = []
    for seed in seeds or SEEDS:
        file = TRAINED_MODELS / f"{model_name}_{variant}_s{seed}.pt"
        if not file.exists():
            raise SystemExit(f"{file} is missing. See README.md, or use: --model smallcnn")
        model = make_model(model_name, pretrained=False)
        model.load_state_dict(torch.load(file, weights_only=True))
        models.append(model.eval())
    return models


@torch.no_grad()
def predict_mean(models, x):
    # seed ensemble: the mean of the probabilities of the 3 networks
    return np.mean([torch.softmax(m(x), 1).numpy() for m in models], axis=0)


# =====================================================================================
# PART 6  ROBUSTNESS: MAKE THE IMAGE WORSE ON PURPOSE
# =====================================================================================
# I damage the RAW image before anything else, so A and B get the same bad image.
# Each damage copies a real problem of ultrasound:
#   speckle        more grain:            I * n, n ~ Gamma(L, 1/L)  (less "looks" L = more grain)
#   blur           out of focus:          Gaussian blur
#   low_contrast   gain too low:          m + c * (I - m)
#   illumination   deep part too dark:    I * exp(-k * y / H)
#   low_res        small image:           make smaller, then bigger again
# The 2 levels were fixed BEFORE i ran the test.
DAMAGE_LEVELS = {
    "speckle": {"moderate": 4.0, "severe": 1.5},
    "blur": {"moderate": 1.5, "severe": 3.0},
    "low_contrast": {"moderate": 0.5, "severe": 0.25},
    "illumination": {"moderate": 1.0, "severe": 2.0},
    "low_res": {"moderate": 0.5, "severe": 0.25},
}


def damage(img, kind, value, seed=0):
    if kind == "none":
        return img
    alpha = None
    if img.ndim == 3 and img.shape[2] == 4:       # keep the alpha channel aside
        alpha = img[:, :, 3:]
        img = img[:, :, :3]
    x = img.astype(np.float32)
    h, w = x.shape[:2]
    if kind == "speckle":
        rng = np.random.default_rng(seed)
        n = rng.gamma(value, 1.0 / value, size=(h, w)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.7)
        n /= n.mean()
        if x.ndim == 3:
            x = x * n[..., None]
        else:
            x = x * n
    elif kind == "blur":
        # same blur on the 256 grid for every image size
        x = cv2.GaussianBlur(x, (0, 0), value * min(h, w) / 256.0)
    elif kind == "low_contrast":
        x = x.mean() + value * (x - x.mean())
    elif kind == "illumination":
        g = np.exp(-value * np.arange(h, dtype=np.float32) / h)[:, None]
        if x.ndim == 3:
            x = x * g[..., None]
        else:
            x = x * g
    elif kind == "low_res":
        small = cv2.resize(x, (max(1, round(w * value)), max(1, round(h * value))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(kind)
    out = np.clip(x, 0, 255).astype(np.uint8)
    if alpha is not None:
        out = np.concatenate([out, alpha], axis=2)
    return out


def damage_list():
    # [(kind, level, value)] with the clean case first
    out = [("none", "clean", 0.0)]
    for kind, levels in DAMAGE_LEVELS.items():
        for level, value in levels.items():
            out.append((kind, level, value))
    return out
