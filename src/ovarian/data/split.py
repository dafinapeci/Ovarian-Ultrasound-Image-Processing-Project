"""Stratified, group-aware train / validation / test split.

Two requirements at once:
  * STRATIFIED - every split keeps roughly the same class proportions as the full data,
    so per-class metrics on the test set are meaningful.
  * GROUPED    - all images of one near-duplicate group go to the same split, so no
    test image has a (near-)copy in the training set.

scikit-learn's ``StratifiedGroupKFold`` solves both. We use it twice:
  1. K1 = round(1 / test_frac) folds over all data   -> 1 fold becomes TEST
  2. K2 = round((1 - test_frac) / val_frac) folds over the rest -> 1 fold becomes VAL
With test_frac = val_frac = 0.15 this gives K1 = 7, K2 = 6, i.e. about 71/14/14 %.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def stratified_group_split(df: pd.DataFrame, test_frac: float, val_frac: float,
                           seed: int, label_col: str = "label",
                           group_col: str = "group") -> pd.Series:
    """Return a Series with values 'train' / 'val' / 'test' aligned with ``df``."""
    y, g = df[label_col].to_numpy(), df[group_col].to_numpy()
    split = np.full(len(df), "train", dtype=object)

    k1 = max(2, round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=k1, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(np.zeros(len(df)), y, g))
    split[test_idx] = "test"

    k2 = max(2, round((1 - test_frac) / val_frac))
    sgkf2 = StratifiedGroupKFold(n_splits=k2, shuffle=True, random_state=seed)
    _, val_local = next(sgkf2.split(np.zeros(len(rest_idx)), y[rest_idx], g[rest_idx]))
    split[rest_idx[val_local]] = "val"
    return pd.Series(split, index=df.index, name="split")


def assert_no_group_leakage(df: pd.DataFrame, group_col: str = "group") -> None:
    """Fail loudly if any duplicate group appears in more than one split."""
    n_splits_per_group = df.groupby(group_col)["split"].nunique()
    bad = n_splits_per_group[n_splits_per_group > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} duplicate groups span several splits: {bad.index[:10].tolist()}")
