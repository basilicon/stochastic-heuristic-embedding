"""
Downstream evaluation of an embedding: classifiers are trained on the training part's embedding and
scored on the held-out part's embedding. Also embedding-quality and collapse measures.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.manifold import trustworthiness
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Fixed, documented classifier settings (identical for every embedding method). Embeddings are
# standardized on the training part inside each pipeline.
CLASSIFIERS = {
    "knn": lambda seed, n: KNeighborsClassifier(n_neighbors=min(5, n - 1)),
    "svm": lambda seed, n: SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed),
    "mlp": lambda seed, n: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
    "gbdt": lambda seed, n: HistGradientBoostingClassifier(random_state=seed),
}


def _scores(clf, Z):
    """Continuous scores for the positive class (binary), for AUROC / AUPRC."""
    if hasattr(clf, "decision_function"):
        try:
            return clf.decision_function(Z)
        except AttributeError:
            pass
    return clf.predict_proba(Z)[:, 1]


# Small hyperparameter grids, chosen by cross-validation on the training embedding only (tune=True).
GRIDS = {
    "knn": {"n_neighbors": [1, 5, 15]},
    "svm": {"C": [0.1, 1.0, 10.0]},
    "mlp": {"alpha": [1e-4, 1e-2, 1.0]},
    "gbdt": {"learning_rate": [0.03, 0.1, 0.3]},
}


def _tuned(name, seed, y_train, binary):
    """GridSearchCV over GRIDS[name] with 3 inner folds of the training part (stratified when possible)."""
    from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
    counts = np.bincount(y_train)
    counts = counts[counts > 0]
    cv = (StratifiedKFold(3, shuffle=True, random_state=seed) if counts.min() >= 3
          else KFold(3, shuffle=True, random_state=seed))
    n_inner = int(len(y_train) * 2 / 3)
    grid = {f"clf__{k}": [v for v in vals if not (k == "n_neighbors" and v >= n_inner)] or [1]
            for k, vals in GRIDS[name].items()}
    pipe = Pipeline([("scale", StandardScaler()), ("clf", CLASSIFIERS[name](seed, len(y_train)))])
    scoring = "average_precision" if binary else "balanced_accuracy"
    # The grid's fits run in parallel on the job's cores (results are identical to a serial run;
    # every fit is seeded). Small training sets are faster serially.
    n_jobs = eval_jobs() if len(y_train) >= 500 else 1
    return GridSearchCV(pipe, grid, cv=cv, scoring=scoring, error_score=0.0, refit=True, n_jobs=n_jobs)


def eval_jobs() -> int:
    """Parallel workers for classifier tuning: SHE_EVAL_JOBS, else the SLURM CPU allocation, else 1."""
    import os
    return int(os.environ.get("SHE_EVAL_JOBS") or os.environ.get("SLURM_CPUS_PER_TASK") or 1)


def classify(Z_train, y_train, Z_test, y_test, classifiers: List[str], seed: int, tune: bool = False) -> Dict[str, dict]:
    out = {}
    binary = len(np.unique(np.concatenate([y_train, y_test]))) == 2
    from joblib import parallel_config
    for name in classifiers:
        clf = (_tuned(name, seed, y_train, binary) if tune
               else make_pipeline(StandardScaler(), CLASSIFIERS[name](seed, len(y_train))))
        # One BLAS/OpenMP thread per tuning worker: with several workers on the task's cores, the
        # gradient-boosting OpenMP threads otherwise oversubscribe them (a >50x slowdown on our cluster).
        # Thread counts don't change any classifier's results.
        with warnings.catch_warnings(), parallel_config(backend="loky", inner_max_num_threads=1):
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)     # e.g. fewer members than folds in a rare class
            clf.fit(Z_train, y_train)
            pred = clf.predict(Z_test)
            m = dict(accuracy=accuracy_score(y_test, pred),
                     balanced_accuracy=balanced_accuracy_score(y_test, pred),
                     macro_f1=f1_score(y_test, pred, average="macro", zero_division=0))
            if binary:
                s = _scores(clf, Z_test)
                m.update(auroc=roc_auc_score(y_test, s), auprc=average_precision_score(y_test, s))
        out[name] = {k: float(v) for k, v in m.items()}
        if tune:
            out[name]["chosen"] = {k.replace("clf__", ""): v for k, v in clf.best_params_.items()}
    return out


def baselines(y_train, y_test) -> dict:
    """No-skill reference levels: majority-class accuracy and, for binary data, prevalence (AUPRC of a random ranking)."""
    maj = np.bincount(y_train).argmax()
    out = dict(majority_accuracy=float(np.mean(y_test == maj)), chance_balanced_accuracy=1 / len(np.unique(y_train)))
    if len(np.unique(y_train)) == 2:
        out["prevalence"] = float(np.mean(y_test == 1))
    return out


def _knn_sets(A, k):
    return NearestNeighbors(n_neighbors=k + 1).fit(A).kneighbors(A, return_distance=False)[:, 1:]


def quality(X, Z, ks=(5, 10), max_points: int = 2000, seed: int = 0) -> dict:
    """
    Structure preservation between input X and embedding Z (computed on held-out points; at most
    `max_points`, subsampled with a fixed seed): trustworthiness, continuity, kNN overlap, and the
    Spearman correlation of pairwise distances.
    """
    if len(X) > max_points:
        idx = np.random.default_rng(seed).choice(len(X), max_points, replace=False)
        X, Z = X[idx], Z[idx]
    out = {}
    for k in ks:
        if k >= len(X) / 2:
            continue
        out[f"trustworthiness@{k}"] = float(trustworthiness(X, Z, n_neighbors=k))
        out[f"continuity@{k}"] = float(trustworthiness(Z, X, n_neighbors=k))
        a, b = _knn_sets(X, k), _knn_sets(Z, k)
        out[f"knn_overlap@{k}"] = float(np.mean([len(set(p) & set(q)) / k for p, q in zip(a, b)]))
    from scipy.spatial.distance import pdist
    dx, dz = pdist(X), pdist(Z)
    out["distance_spearman"] = float(spearmanr(dx, dz).statistic)
    out["stress"] = normalized_stress(dx, dz)
    return out


def normalized_stress(dx: np.ndarray, dz: np.ndarray) -> float:
    """
    Kruskal stress-1 with optimal scaling of the embedding distances:
    min_a sqrt(sum (dx - a dz)^2 / sum dx^2), a = <dx, dz> / <dz, dz>. 0 = distances preserved up to scale.
    """
    a = float(dx @ dz) / max(float(dz @ dz), 1e-30)
    return float(np.sqrt(((dx - a * dz) ** 2).sum() / max(float(dx @ dx), 1e-30)))


def collapse(Z) -> dict:
    """Effective rank (exp of the entropy of normalized singular values) and share of variance in the top component."""
    Zc = Z - Z.mean(0)
    s = np.linalg.svd(Zc, compute_uv=False)
    if s.sum() == 0:
        return dict(effective_rank=0.0, top_component_variance=1.0, mean_norm=0.0)
    p = s / s.sum()
    var = s ** 2
    return dict(effective_rank=float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())),
                top_component_variance=float(var[0] / var.sum()),
                mean_norm=float(np.linalg.norm(Z, axis=1).mean()))
