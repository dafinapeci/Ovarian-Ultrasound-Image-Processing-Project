"""Near-duplicate detection with a self-implemented perceptual hash (pHash).

WHY: public medical datasets often contain the same scan several times (re-exports,
consecutive video frames, flipped/rotated "augmented" copies). If one copy lands in the
training set and another in the test set, the CNN is partly tested on images it has
already seen and the test accuracy is optimistically biased (data leakage). We therefore
group near-identical images and keep every group entirely inside one split.

pHash ALGORITHM (Zauner, 2010), implemented here with OpenCV primitives:
    1. convert to grayscale and resize to S x S with S = hash_size * highfreq_factor
       (area interpolation = low-pass filter, removes speckle/JPEG detail)
    2. compute the 2-D Discrete Cosine Transform  F(u,v) of the S x S image
    3. keep the top-left hash_size x hash_size block of F: the lowest spatial
       frequencies, which encode the coarse structure of the image
    4. bit(u,v) = 1  if F(u,v) > median(block)  else 0      -> hash_size**2 bits
Two images are compared with the Hamming distance (number of differing bits). Small
changes (JPEG re-compression, brightness shift, slight resize) flip few bits; different
images differ in about half of the bits.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from ..utils import imread_any

# The 8 symmetries of a square (dihedral group D4): identity, 3 rotations and 4 flips.
DIHEDRAL = [
    lambda a: a,
    lambda a: np.rot90(a, 1),
    lambda a: np.rot90(a, 2),
    lambda a: np.rot90(a, 3),
    lambda a: np.fliplr(a),
    lambda a: np.flipud(a),
    lambda a: np.rot90(np.fliplr(a), 1),
    lambda a: np.rot90(np.fliplr(a), 3),
]


def phash_bits(small_gray: np.ndarray, hash_size: int) -> np.ndarray:
    """Steps 2-4 of pHash on an already-resized float32 image. Returns a bool vector."""
    dct = cv2.dct(np.ascontiguousarray(small_gray, dtype=np.float32))
    block = dct[:hash_size, :hash_size]
    return (block > np.median(block)).ravel()


def image_hashes(path: Path, hash_size: int, highfreq_factor: int, dihedral: bool) -> np.ndarray:
    """Return a (T, hash_size**2) bool array: one hash per dihedral transform (T=8 or 1)."""
    img = imread_any(path, cv2.IMREAD_GRAYSCALE)
    s = hash_size * highfreq_factor
    small = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
    transforms = DIHEDRAL if dihedral else DIHEDRAL[:1]
    return np.stack([phash_bits(t(small), hash_size) for t in transforms])


def _pack(bits: np.ndarray) -> np.ndarray:
    """Pack bool bits along the last axis into uint64 words (for fast XOR + popcount)."""
    packed = np.packbits(bits, axis=-1)                       # uint8, nbits/8 bytes
    pad = (-packed.shape[-1]) % 8
    if pad:
        packed = np.concatenate([packed, np.zeros(packed.shape[:-1] + (pad,), np.uint8)], axis=-1)
    return packed.view(np.uint64)


def compute_all_hashes(paths: list[Path], hash_size: int, highfreq_factor: int,
                       dihedral: bool) -> np.ndarray:
    """Hash every image. Output shape: (N, T, words) uint64."""
    bits = np.stack([image_hashes(p, hash_size, highfreq_factor, dihedral)
                     for p in tqdm(paths, desc="Perceptual hashing")])
    return _pack(bits)


def pairwise_hamming(H: np.ndarray, chunk: int = 48) -> np.ndarray:
    """Distance matrix D[i, j] = min over transforms t of Hamming(T_t(i), j).

    H: (N, T, W) packed hashes, H[:, 0] is the untransformed image. The result is made
    symmetric with min(D, D^T). Memory: N*N uint16 (~95 MB for N = 6,876).
    """
    n = H.shape[0]
    ref = H[:, 0, :]                                          # (N, W)
    D = np.empty((n, n), dtype=np.uint16)
    for start in tqdm(range(0, n, chunk), desc="Hamming distances"):
        q = H[start:start + chunk]                            # (c, T, W)
        x = np.bitwise_xor(q[:, :, None, :], ref[None, None, :, :])   # (c, T, N, W)
        d = np.bitwise_count(x).sum(axis=-1, dtype=np.uint16)          # (c, T, N)
        D[start:start + chunk] = d.min(axis=1)
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, np.iinfo(np.uint16).max)              # ignore self-matches
    return D


# =============================================================================
# Stage 2: geometric verification with ORB keypoints + RANSAC
# =============================================================================
# pHash compares images pixel-position by pixel-position (through the DCT), so a scan that
# was SHIFTED, ZOOMED or slightly ROTATED (offline augmentation) looks "different" to it.
# Local keypoint matching does not have this weakness:
#   1. ORB (Rublee et al., 2011) detects FAST corners and describes each with a 256-bit
#      rotation-aware BRIEF descriptor.
#   2. Descriptors of image A are matched to their 2 nearest neighbours in image B
#      (Hamming distance); Lowe's ratio test keeps a match only if the best neighbour is
#      clearly better than the second best (d1 < 0.75 * d2) -> removes ambiguous matches.
#   3. RANSAC fits a 4-DOF similarity transform (rotation, uniform scale, translation)
#      x' = s R x + t  to the surviving matches; the INLIER count is the number of matches
#      consistent with one single geometric transform.
# Two different scans give only a handful of chance inliers; the same scan under a
# shift/zoom/rotation gives tens to hundreds, because the speckle pattern itself matches.
ORB_SIZE = 256


def orb_features(img_gray: np.ndarray, nfeatures: int = 800) -> tuple[np.ndarray, np.ndarray | None]:
    orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=10)
    kps, desc = orb.detectAndCompute(img_gray, None)
    return np.float32([k.pt for k in kps]).reshape(-1, 2), desc


def load_orb_set(path: Path) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """ORB features of the image and of its horizontal and vertical mirror.

    ORB is rotation-invariant but NOT mirror-invariant, and the dataset contains mirrored
    copies, so the mirrors are described as well.
    """
    img = cv2.resize(imread_any(path, cv2.IMREAD_GRAYSCALE), (ORB_SIZE, ORB_SIZE),
                     interpolation=cv2.INTER_AREA)
    return [orb_features(img), orb_features(np.ascontiguousarray(np.fliplr(img))),
            orb_features(np.ascontiguousarray(np.flipud(img)))]


def ransac_inliers(a, b, ratio: float = 0.75, reproj_px: float = 4.0) -> int:
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < 6:
        return 0
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=reproj_px)
    return int(mask.sum()) if mask is not None else 0


_FEATS = None          # set once per worker process (avoids re-sending the features per task)


def _init_worker(feats):
    global _FEATS
    _FEATS = feats


def _orb_row(i):
    a = _FEATS[i][0]
    return [max(ransac_inliers(a, fb) for fb in _FEATS[j]) for j in range(i + 1, len(_FEATS))]


def orb_inlier_matrix(paths: list[Path], workers: int = 0) -> np.ndarray:
    """Symmetric matrix S[i, j] = RANSAC inliers between image i and image j (or its mirrors)."""
    from concurrent.futures import ProcessPoolExecutor
    import os

    feats = [load_orb_set(p) for p in tqdm(paths, desc="ORB features", leave=False)]
    n = len(feats)
    S = np.zeros((n, n), dtype=np.int32)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(feats,)) as ex:
        for i, row in enumerate(tqdm(ex.map(_orb_row, range(n), chunksize=4),
                                     total=n, desc="ORB+RANSAC matching", leave=False)):
            S[i, i + 1:] = row
    return np.maximum(S, S.T)


def group_near_duplicates(D: np.ndarray, max_hamming: int) -> np.ndarray:
    """Connected components of the graph 'i -- j if D[i, j] <= max_hamming'.

    Each image gets a group id; images in the same group must stay in the same split.
    Note the transitivity: if A~B and B~C then A, B, C share a group even when A and C
    are further apart than the threshold (this is the conservative choice for leakage).
    """
    i, j = np.nonzero(D <= max_hamming)
    n = D.shape[0]
    graph = coo_matrix((np.ones_like(i, dtype=np.uint8), (i, j)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels
