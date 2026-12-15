"""
Confirmatory test of heuristic classes.

    python scripts/class_analysis.py [--results results_bench] [--out results_bench/class_analysis]

Each heuristic class is treated as a method and selected over its own settings:
  size            the four original size heuristics (greedy path, MST length, centroid distance, log volume)
  spectral shape  effective rank
  orientation     axis alignment
  local angle     single-anchor angular volume
  cosine          cosine coherence (between classes; reported on its own)
They are compared with P-MDS and Pairwise SHE on the outer test halves, in the paper's cells (U = 2-16).

Real data: LODO, nested and median selection; Friedman/Nemenyi; Wilcoxon of each class against P-MDS,
Holm-corrected across the five classes; TOST against P-MDS at margins 0.02 and 0.05.
Manifolds: LODO and median selection on geodesic Spearman (manifold trustworthiness@10 where there is no
closed form); the same tests.

Sensitivity (amendment 4): the three failed axis-alignment jobs are given the no-skill score
(chance balanced accuracy on Isolet; 0 geodesic Spearman on the swiss roll) and everything is repeated.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from she_bench.analysis import (_md, bootstrap_ci, friedman_nemenyi, holm, label_methods, matrix,
                                selected_scores, tost)

warnings.filterwarnings("ignore")

DIMS = [2, 4, 8, 16]
SIZE = {"greedy_path", "mst_length", "distance_to_centroid", "log_volume"}
CLASS_OF = {**{h: "size" for h in SIZE}, "pairwise": "pairwise_she", "cosine_coherence": "cosine",
            "effective_rank": "spectral_shape", "axis_alignment": "orientation", "log_angular_volume": "local_angle"}
CLASSES = ["size", "spectral_shape", "orientation", "local_angle", "cosine"]
NAMES = {"pmds": "P-MDS", "pairwise_she": "Pairwise SHE", "size": "Size", "spectral_shape": "Spectral shape",
         "orientation": "Orientation", "local_angle": "Local angle", "cosine": "Cosine coherence"}
METHODS = ["pmds", "pairwise_she"] + CLASSES
MARGINS = (0.02, 0.05)


def relabel(df: pd.DataFrame) -> pd.DataFrame:
    """P-MDS stays; every SHE row becomes its class; everything else is dropped."""
    df = label_methods(df)
    she = df.method == "she"
    df.loc[she, "method"] = df.loc[she, "param_heuristic"].map(CLASS_OF)
    return df[df.method.isin(METHODS)]


def failed_specs(R: str, exp: str) -> list:
    return [json.load(open(f))["spec"] for f in glob.glob(os.path.join(R, exp, "**", "*.error.json"), recursive=True)]


def _params(p: dict) -> str:
    return json.dumps(p)          # same format as the collected `params` column


# ---------------------------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------------------------

def compare(M: pd.DataFrame) -> dict:
    """Friedman/Nemenyi over all methods; Wilcoxon and TOST of each class (and Pairwise SHE) vs P-MDS."""
    fr = friedman_nemenyi(M)
    rows = []
    for m in [c for c in M.columns if c != "pmds"]:
        d = (M[m] - M["pmds"]).values            # positive = class better than P-MDS
        p = float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
        lo, hi = bootstrap_ci(d)
        r = dict(method=m, mean_diff=d.mean(), ci95_low=lo, ci95_high=hi, wins=int((d > 0).sum()),
                 losses=int((d < 0).sum()), p=p)
        for mg in MARGINS:
            t = tost(d, mg)
            r[f"p_tost_{mg}"] = t["p"]
        rows.append(r)
    W = pd.DataFrame(rows).set_index("method")
    cls = [c for c in CLASSES if c in W.index]
    W["p_holm"] = np.nan
    W.loc[cls, "p_holm"] = holm(W.loc[cls, "p"])
    summary = pd.DataFrame({"mean_skill": M.mean(), "mean_rank": fr["mean_rank"]}).sort_values("mean_rank")
    return dict(M=M, fr=fr, W=W, summary=summary)


def report(name: str, res: dict, value: str) -> list:
    fr, W, S = res["fr"], res["W"], res["summary"]
    S = S.rename(index=NAMES).round(3)
    W = W.rename(index=NAMES).round(4)
    return [f"### {name}", "",
            f"Friedman chi2 = {fr['chi2']:.1f}, p = {fr['p']:.2g} ({fr['n_methods']} methods, {fr['n_datasets']} "
            f"datasets); Nemenyi CD = {fr['cd']:.2f} ranks.", "",
            _md(S.rename_axis("method")), "",
            f"Each method minus P-MDS ({value}; positive = better than P-MDS). Wilcoxon over datasets; Holm across "
            f"the five classes; TOST p at margins {MARGINS}:", "",
            _md(W.rename_axis("method")), ""]


# ---------------------------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------------------------

def real(R: str, sensitivity: bool) -> dict:
    a = pd.read_csv(os.path.join(R, "revision", "results.csv"), low_memory=False)
    b = pd.read_csv(os.path.join(R, "revision_classes", "results.csv"), low_memory=False)
    df = relabel(pd.concat([a, b], ignore_index=True))
    if sensitivity:
        add = []
        for s in failed_specs(R, "revision_classes"):
            ref = df[(df.dataset == s["dataset"]) & (df.seed == s["seed"])].iloc[0]
            add.append(dict(kind=s["kind"], dataset=s["dataset"], seed=s["seed"], fold=s["fold"],
                            method=CLASS_OF[s["params"]["heuristic"]], params=_params(s["params"]), dim=s["dim"],
                            classifier="failed", balanced_accuracy=ref.chance_balanced_accuracy,
                            auprc=ref.prevalence if pd.notna(ref.get("auprc")) else np.nan,
                            prevalence=ref.prevalence, chance_balanced_accuracy=ref.chance_balanced_accuracy,
                            param_heuristic=s["params"]["heuristic"]))
        df = pd.concat([df, pd.DataFrame(add)], ignore_index=True)
    scores = selected_scores(df)
    return {s: compare(matrix(scores, s, DIMS)[METHODS]) for s in ("lodo", "nested", "median")}


# ---------------------------------------------------------------------------------------------
# Manifolds
# ---------------------------------------------------------------------------------------------

def synthetic(R: str, sensitivity: bool) -> dict:
    a = pd.read_csv(os.path.join(R, "synthetic", "results.csv"), low_memory=False)
    b = pd.read_csv(os.path.join(R, "synthetic_classes", "results.csv"), low_memory=False)
    df = relabel(pd.concat([a, b], ignore_index=True))
    df = df[df.kind == "outer"]
    df["struct"] = df.geodesic_spearman.fillna(df["manifold_trustworthiness@10"])
    J = df.groupby(["dataset", "seed", "method", "params", "dim"], as_index=False).struct.mean()
    if sensitivity:
        add = [dict(dataset=s["dataset"], seed=s["seed"], method=CLASS_OF[s["params"]["heuristic"]],
                    params=_params(s["params"]), dim=s["dim"], struct=0.0)
               for s in failed_specs(R, "synthetic_classes")]
        J = pd.concat([J, pd.DataFrame(add)], ignore_index=True)
    keys = ["dataset", "seed", "dim"]
    out = {}
    for sel in ("lodo", "median"):
        rows = []
        for m, g in J.groupby("method"):
            if sel == "median" or g.params.nunique() == 1:
                rows.append(g.groupby(keys, as_index=False).struct.median().assign(method=m))
                continue
            ranked = g.assign(rank=g.groupby(keys).struct.rank(ascending=False))
            for ds in g.dataset.unique():
                chosen = ranked[ranked.dataset != ds].groupby("params")["rank"].mean().idxmin()
                rows.append(g[(g.dataset == ds) & (g.params == chosen)][keys + ["struct"]].assign(method=m))
        S = pd.concat(rows)
        M = S.groupby(["dataset", "method"]).struct.mean().unstack()[METHODS]
        out[sel] = compare(M)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_bench")
    ap.add_argument("--out", default=os.path.join("results_bench", "class_analysis"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    md = ["# Confirmatory test of heuristic classes", "",
          "Outer test halves; cells U = 2, 4, 8, 16 "
          "(real data, skill scale) and U = 2, 4, 8 (manifolds, structure score).", ""]
    for sens in (False, True):
        tag = "sensitivity" if sens else "primary"
        md += [f"## {'Sensitivity: failed jobs scored as no skill' if sens else 'Primary analysis'}", ""]
        for part, fn, value in [("real", real, "skill"), ("synthetic", synthetic, "structure score")]:
            res = fn(args.results, sens)
            for sel, r in res.items():
                md += report(f"{part}, {sel}", r, value)
                r["M"].to_csv(os.path.join(args.out, f"{tag}_{part}_{sel}_matrix.csv"))
                r["W"].to_csv(os.path.join(args.out, f"{tag}_{part}_{sel}_vs_pmds.csv"))
                r["summary"].to_csv(os.path.join(args.out, f"{tag}_{part}_{sel}_summary.csv"))
    text = "\n".join(md)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
