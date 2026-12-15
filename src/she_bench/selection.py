"""
Choosing settings and comparing selection rules on outer test scores.

Input: the table from `she-bench collect`. Each job is scored by the dataset's primary metric
(AUPRC for binary data, balanced accuracy for multi-class), averaged over classifiers. For every
method with several settings, and every (dataset, seed, dim):

- nested : the setting with the best mean score over the inner folds of the outer training part;
           reported with its outer test score.
- lodo   : leave-one-dataset-out default, i.e. the setting with the best mean rank (among this
           method's settings) on all *other* datasets; reported on the held-out dataset.
- lodo_equal : average ranks within each other dataset first, giving datasets equal weight.
- median : the median outer test score over all settings (a typical setting).
- oracle : the best outer test score (optimistic; for reference only, never for claims).

Methods with a single setting are reported as "fixed".
"""
from __future__ import annotations

import pandas as pd

from .data import DATASETS, split_name

KEYS = ["dataset", "seed", "dim"]


def primary_metric(df: pd.DataFrame, dataset: str) -> str:
    """The dataset's primary metric: from the registry, else AUPRC when every row has one (binary data)."""
    base = split_name(dataset)[0]
    if base in DATASETS:
        return DATASETS[base].metric
    return "auprc" if "auprc" in df and df.loc[df.dataset == dataset, "auprc"].notna().all() else "balanced_accuracy"


def job_scores(df: pd.DataFrame) -> pd.DataFrame:
    """One row per job: the primary metric averaged over classifiers."""
    metric = df["dataset"].map({d: primary_metric(df, d) for d in df["dataset"].unique()})
    score = df["balanced_accuracy"].where(metric == "balanced_accuracy", df.get("auprc"))
    df = df.assign(score=score)
    cols = ["kind", "dataset", "seed", "fold", "method", "params", "dim"]
    out = df.groupby(cols, dropna=False, as_index=False)["score"].mean()
    out["dim"] = out["dim"].fillna(-1).astype(int)     # dim-free methods (raw) get dim -1
    return out


def select(df: pd.DataFrame, which=("nested", "lodo", "median", "oracle")) -> pd.DataFrame:
    s = job_scores(df)
    outer = s[s.kind == "outer"].drop(columns=["kind", "fold"])
    inner = s[s.kind == "inner"].drop(columns=["kind"])
    rows = []
    for method, g in outer.groupby("method"):
        n_set = g["params"].nunique()
        if n_set == 1:
            for _, r in g.iterrows():
                rows.append(dict(method=method, selection="fixed", params=r.params, score=r.score,
                                 **{k: r[k] for k in KEYS}))
            continue
        if "median" in which or "oracle" in which:
            for key, h in g.groupby(KEYS):
                base = dict(zip(KEYS, key), method=method)
                if "median" in which:
                    rows.append(dict(base, selection="median", params=None, score=h.score.median()))
                if "oracle" in which:
                    best = h.loc[h.score.idxmax()]
                    rows.append(dict(base, selection="oracle", params=best.params, score=best.score))
        if "nested" in which:
            gi = inner[inner.method == method]
            if len(gi):
                mean_inner = gi.groupby(KEYS + ["params"], as_index=False)["score"].mean()
                for key, h in mean_inner.groupby(KEYS):
                    chosen = h.loc[h.score.idxmax(), "params"]
                    hit = g[(g.dataset == key[0]) & (g.seed == key[1]) & (g.dim == key[2]) & (g.params == chosen)]
                    if len(hit):
                        rows.append(dict(zip(KEYS, key), method=method, selection="nested", params=chosen,
                                         score=float(hit.score.iloc[0])))
        for rule in ("lodo", "lodo_equal"):
            if rule not in which:
                continue
            ranked = g.assign(rank=g.groupby(KEYS)["score"].rank(ascending=False, method="average"))
            for ds in g.dataset.unique():
                others = ranked[ranked.dataset != ds]
                if others.empty:
                    continue
                if rule == "lodo_equal":
                    others = others.groupby(["dataset", "params"], as_index=False)["rank"].mean()
                # Settings must have been run on the other datasets to be chosen
                chosen = others.groupby("params")["rank"].mean().idxmin()
                for _, r in g[(g.dataset == ds) & (g.params == chosen)].iterrows():
                    rows.append(dict(method=method, selection=rule, params=chosen, score=r.score,
                                     **{k: r[k] for k in KEYS}))
    return pd.DataFrame(rows)
