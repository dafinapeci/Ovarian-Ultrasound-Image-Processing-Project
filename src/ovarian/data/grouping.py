"""Three-stage duplicate / same-scan grouping used before any train/test split.

    Stage 1  MD5 checksum        -> byte-identical files are collapsed to one image
    Stage 2  pHash + Hamming     -> mirrored / re-encoded copies are linked
    Stage 3  ORB + RANSAC        -> shifted / zoomed copies and other frames of the
                                    same patient are linked (within each class)

The final ``group`` id is a connected component of the union of the stage-2 and stage-3
links. All images that share a group id must be placed in the same split.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..config import image_path
from .dedup import compute_all_hashes, group_near_duplicates, orb_inlier_matrix, pairwise_hamming


def collapse_exact_duplicates(inv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 1. Keep the first copy (lowest file index) of every MD5.

    Returns (unique_images, conflicts). ``conflicts`` lists identical files that carry
    different labels (label noise); they are removed from the unique table.
    """
    inv = inv.copy()
    inv["file_index"] = inv["rel_path"].str.extract(r"_(\d+)\.\w+$")[0].astype(float)
    inv = inv.sort_values(["label", "file_index", "rel_path"])
    n_labels = inv.groupby("md5")["label"].transform("nunique")
    conflicts = inv[n_labels > 1]
    inv = inv[n_labels == 1]
    inv["n_copies"] = inv.groupby("md5")["md5"].transform("size")
    uniq = inv.drop_duplicates("md5", keep="first").reset_index(drop=True)
    return uniq, conflicts


def _cached(path: Path, paths: list[str], key: str):
    if path.exists():
        with np.load(path, allow_pickle=True) as z:      # 'with' closes the file (Windows lock)
            if list(z["paths"]) == paths:
                return z[key]
    return None


def assign_groups(inv: pd.DataFrame, cfg: dict, cache_dir: Path, tag: str):
    """Run the three stages. Returns (unique_df, D, orb_matrices, conflicts).

    unique_df columns added: n_copies, hash_idx, nn_hamming, phash_group, scan_group_local,
    group. D is the pHash distance matrix (rows = unique_df order). orb_matrices maps
    class label -> (representative paths, inlier matrix S).
    """
    dc = cfg["dedup"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq, conflicts = collapse_exact_duplicates(inv)
    paths = uniq["rel_path"].tolist()

    # ---- Stage 2: perceptual hash ------------------------------------------------------
    hfile = cache_dir / f"phash_{tag}_{dc['hash_size']}_{dc['highfreq_factor']}_{int(dc['dihedral'])}.npz"
    H = _cached(hfile, paths, "H")
    if H is None:
        H = compute_all_hashes([image_path(cfg, p) for p in paths], dc["hash_size"],
                               dc["highfreq_factor"], dc["dihedral"])
        np.savez(hfile, H=H, paths=np.array(paths, dtype=object))
    D = pairwise_hamming(H)
    uniq["hash_idx"] = np.arange(len(uniq))
    uniq["nn_hamming"] = D.min(axis=1)
    uniq["phash_group"] = group_near_duplicates(D, dc["phash_max_hamming"])

    # ---- Stage 3: ORB + RANSAC on one representative per pHash group, within each class --
    r0, c0 = np.nonzero(D <= dc["phash_max_hamming"])          # stage-2 links (edge list)
    rows, cols = [r0], [c0]
    orb = {}
    for label, sub in uniq.groupby("label", sort=True):
        reps = sub.drop_duplicates("phash_group")
        rep_paths = reps["rel_path"].tolist()
        c = cfg["active_classes"][label]
        ofile = cache_dir / f"orb_{c['source']}_{c['folder']}.npz"
        S = _cached(ofile, rep_paths, "S")
        if S is None:
            print(f"  ORB+RANSAC: {c['name']} ({len(reps)} representatives) ...", flush=True)
            S = orb_inlier_matrix([image_path(cfg, p) for p in rep_paths])
            np.savez(ofile, S=S, paths=np.array(rep_paths, dtype=object))
        orb[label] = (rep_paths, S)
        a, b = np.nonzero(np.triu(S >= dc["orb_min_inliers"], k=1))
        rows.append(reps.index.to_numpy()[a])
        cols.append(reps.index.to_numpy()[b])
        _, local = connected_components(S >= dc["orb_min_inliers"], directed=False)
        rep_scan = dict(zip(reps["phash_group"], local))
        uniq.loc[sub.index, "scan_group_local"] = sub["phash_group"].map(rep_scan).to_numpy()

    # ---- union of both link types -> final group --------------------------------------
    r, cidx = np.concatenate(rows), np.concatenate(cols)
    n = len(uniq)
    graph = coo_matrix((np.ones(len(r), np.uint8), (r, cidx)), shape=(n, n))
    _, uniq["group"] = connected_components(graph, directed=False)
    return uniq, D, orb, conflicts
