"""
Dataset loading and the leakage-free split protocol.

Each dataset is a folder `<SHE_DATA_ROOT>/<name>/` with `X.csv` (samples x features) and `y.csv`
(labels). Headers are detected rather than assumed (a header-less CSV once lost its first sample),
and every benchmark dataset is checked against its verified shape and class counts.

Protocol: a stratified 50/50 split per seed. Features are standardized with statistics of the
training half only; embeddings are fit on the (standardized) training half only.
"""
from __future__ import annotations

import hashlib
import uuid
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def data_root() -> str:
    default = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "datasets"))
    return os.environ.get("SHE_DATA_ROOT", default)


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    shape: Tuple[int, int]
    class_counts: Tuple[int, ...]       # sorted descending
    label: str                          # short display name for tables
    metric: str                         # primary metric: "auprc" (binary) or "balanced_accuracy"


# Verified against the original sources; see each dataset's README.md.
DATASETS: Dict[str, DatasetInfo] = {d.name: d for d in [
    DatasetInfo("cns_pomeroy", (60, 7129), (39, 21), "CNS", "auprc"),
    DatasetInfo("leukemia_golub", (72, 7129), (47, 25), "Leukemia", "auprc"),
    DatasetInfo("lymphoma_alizadeh", (96, 4026), (46, 11, 10, 9, 6, 6, 4, 2, 2), "Lymphoma", "balanced_accuracy"),
    DatasetInfo("GDS4516", (104, 54675), (66, 38), "GDS4516", "auprc"),
    DatasetInfo("GDS4278_mutated_vs_wt", (154, 54675), (132, 22), "GDS4278", "auprc"),
    DatasetInfo("gcm_ramaswamy", (190, 16063), (30, 22, 20, 11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10), "GCM",
                "balanced_accuracy"),
    DatasetInfo("arcene", (200, 10000), (112, 88), "Arcene", "auprc"),
    DatasetInfo("madelon", (2600, 500), (1300, 1300), "Madelon", "auprc"),
    DatasetInfo("gisette", (7000, 5000), (3500, 3500), "Gisette", "auprc"),
    DatasetInfo("isolet", (7797, 617), (300,) * 24 + (299, 298), "Isolet", "balanced_accuracy"),
]}


def _first_row(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [t.strip().strip('"') for t in f.readline().strip().split(",")]


def _is_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _x_has_header(path: str) -> bool:
    row = _first_row(path)
    return not all(map(_is_number, row)) or row == [str(i) for i in range(len(row))]


def _y_has_header(path: str) -> bool:
    return not all(map(_is_number, _first_row(path)))


def _read_csvs(folder: str) -> Tuple[np.ndarray, np.ndarray]:
    xp, yp = os.path.join(folder, "X.csv"), os.path.join(folder, "y.csv")
    X_df = pd.read_csv(xp, header=0 if _x_has_header(xp) else None)
    y_df = pd.read_csv(yp, header=0 if _y_has_header(yp) else None)
    X = X_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
    y = LabelEncoder().fit_transform(y_df.iloc[:, -1].to_numpy())
    return X, y.astype(np.int64)


def split_name(name: str) -> Tuple[str, Optional[str]]:
    """'leukemia_golub@x100' -> ('leukemia_golub', 'x100')."""
    base, _, variant = name.partition("@")
    return base, (variant or None)


def apply_variant(X: np.ndarray, variant: Optional[str]) -> np.ndarray:
    """
    Input transformations for the scale-invariance experiment (applied before splitting):
      x<c>        multiply every feature by c (global rescaling)
      aniso<s>    multiply each feature by 10**u, u ~ Uniform(-2, 2) drawn with seed s (per-feature rescaling)
    """
    if variant is None:
        return X
    if variant.startswith("x"):
        return (X * float(variant[1:])).astype(np.float32)
    if variant.startswith("aniso"):
        f = 10 ** np.random.RandomState(int(variant[5:] or 0)).uniform(-2, 2, size=X.shape[1])
        return (X * f).astype(np.float32)
    raise ValueError(f"unknown dataset variant '{variant}'")


def load_dataset(name: str, root: Optional[str] = None, check: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Unscaled features (float32) and integer labels, for real (CSV), synthetic (syn_...) and variant (...@...) names."""
    base, variant = split_name(name)
    from .synthetic import generate, is_synthetic
    if is_synthetic(base):
        X, y = generate(base)[:2]
    else:
        X, y = _load_csv_dataset(base, root, check)
    return apply_variant(X, variant), y


def dataset_shape(name: str) -> Tuple[int, int]:
    base, _ = split_name(name)
    return DATASETS[base].shape if base in DATASETS else load_dataset(name)[0].shape


@lru_cache(maxsize=4)
def _load_csv_dataset(name: str, root: Optional[str] = None, check: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Unscaled features (float32) and integer labels. Parsed CSVs are cached as .npz next to the data."""
    root = root or data_root()
    folder = os.path.join(root, name)
    stamp = "".join(f"{os.path.getsize(os.path.join(folder, f))}:{os.path.getmtime(os.path.join(folder, f))}"
                    for f in ("X.csv", "y.csv"))
    cache = os.path.join(root, "_cache", "she_bench", f"{name}_{hashlib.md5(stamp.encode()).hexdigest()[:10]}.npz")
    X = y = None
    if os.path.exists(cache):
        try:
            with np.load(cache) as z:
                X, y = z["X"], z["y"]
        except Exception:      # unreadable (e.g. another job is replacing it): fall back to the CSVs
            X = y = None
    if X is None:
        X, y = _read_csvs(folder)
        # Many array tasks can start on an uncached dataset at once: each writes its own temporary
        # file, and a failed rename (another task got there first) is harmless.
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            tmp = f"{cache}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
            with open(tmp, "wb") as f:
                np.savez(f, X=X, y=y)
            os.replace(tmp, cache)
        except OSError:
            pass
    if len(X) != len(y):
        raise ValueError(f"{name}: X has {len(X)} rows but y has {len(y)}")
    info = DATASETS.get(name)
    if check and info is not None:
        if X.shape != info.shape:
            raise ValueError(f"{name}: shape {X.shape}, expected {info.shape}")
        counts = tuple(sorted(np.bincount(y).tolist(), reverse=True))
        if info.class_counts is not None and counts != info.class_counts:
            raise ValueError(f"{name}: class counts {counts}, expected {info.class_counts}")
    return X, y


@dataclass
class Split:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray
    prep: dict = field(default_factory=dict)     # preprocessing times (set by the runner)


def _stratify_labels(y: np.ndarray, n_parts: int) -> Optional[np.ndarray]:
    return y if np.bincount(y).min() >= n_parts else None


def scale_split(X_train: np.ndarray, X_test: np.ndarray, standardize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize with training statistics only (constant features stay 0). standardize=False passes data through."""
    if not standardize:
        return X_train.astype(np.float32), X_test.astype(np.float32)
    sc = StandardScaler().fit(X_train)
    return sc.transform(X_train).astype(np.float32), sc.transform(X_test).astype(np.float32)


def outer_split(X: np.ndarray, y: np.ndarray, seed: int, test_size: float = 0.5, standardize: bool = True) -> Split:
    """Stratified train/test split for this seed, standardized on the training part."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=_stratify_labels(y, 2))
    Xtr, Xte = scale_split(X[tr], X[te], standardize)
    return Split(Xtr, Xte, y[tr], y[te], tr, te)


def inner_splits(y_train: np.ndarray, n_folds: int, seed: int):
    """Folds of the outer training part for nested selection (stratified when every class allows it)."""
    k = n_folds
    if np.bincount(y_train).min() >= k:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    else:
        cv = KFold(n_splits=k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y_train)), y_train))


def inner_split(split: Split, fold: int, n_folds: int, seed: int, standardize: bool = True) -> Split:
    """Fold `fold` of the outer training part, re-standardized on the inner training part."""
    tr, va = inner_splits(split.y_train, n_folds, seed)[fold]
    # Re-standardizing the (already outer-standardized) training rows on the inner training part is
    # equivalent to standardizing the raw rows on it: both are affine per feature.
    X, y = split.X_train, split.y_train
    Xtr, Xva = scale_split(X[tr], X[va], standardize)
    return Split(Xtr, Xva, y[tr], y[va], split.train_idx[tr], split.train_idx[va])
