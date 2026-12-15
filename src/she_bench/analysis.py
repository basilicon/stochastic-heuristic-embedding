"""
Statistical analysis of a benchmark.

- One score per (method, selection, dataset, latent dim): the selected setting's primary metric,
  averaged over classifiers and then over seeds.
- Datasets are the unit of analysis (n = 10).
- For averaging across datasets, scores are put on a common "skill" scale, (score - no_skill) /
  (1 - no_skill). The no-skill level is the prevalence for AUPRC and 1/K for balanced accuracy. Raw
  AUPRC is never averaged across datasets.

Tests:
- Friedman test over methods with datasets as blocks, Nemenyi critical difference for the average ranks;
- paired Wilcoxon signed-rank tests across datasets (a reference method vs. each other method), Holm-corrected;
- TOST equivalence (paired t) on the skill scale with a stated margin;
- bootstrap confidence intervals over datasets.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .data import DATASETS, split_name
from .selection import job_scores, primary_metric, select

SELECTIONS = ("nested", "lodo", "median")
REFERENCE_ONLY = {"raw"}           # shown for reference, not ranked (no latent dimension)


# ---------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------

def label_methods(df: pd.DataFrame) -> pd.DataFrame:
    """Separate variants that are different methods but share an implementation (geodesic P-MDS)."""
    df = df.copy()
    if "param_geo_graph" in df:
        geo = (df.method == "pmds") & df.param_geo_graph.notna()
        df.loc[geo, "method"] = "gpmds"
    return df


def no_skill(df: pd.DataFrame) -> pd.Series:
    """No-skill level of each dataset's primary metric (prevalence or 1/K), averaged over seeds."""
    out = {}
    for d, g in df[df.kind == "outer"].groupby("dataset"):
        m = primary_metric(g, d)
        col = "prevalence" if m == "auprc" else "chance_balanced_accuracy"
        out[d] = float(g.groupby("seed")[col].mean().mean())
    return pd.Series(out, name="no_skill")


def selected_scores(df: pd.DataFrame, selections: Iterable[str] = SELECTIONS) -> pd.DataFrame:
    """
    One row per (method, selection, dataset, dim): the selected setting's score averaged over seeds.
    Single-setting methods ("fixed") are repeated under every selection mode, so each mode gives a full table.
    """
    sel = select(df, which=tuple(selections) + ("oracle",))
    fixed = sel[sel.selection == "fixed"]
    parts = [sel[sel.selection != "fixed"]]
    for s in tuple(selections) + ("oracle",):
        parts.append(fixed.assign(selection=s))
    sel = pd.concat(parts, ignore_index=True)
    out = sel.groupby(["method", "selection", "dataset", "dim"], as_index=False).agg(
        score=("score", "mean"), seeds=("score", "size"))
    ns = no_skill(df)
    out["no_skill"] = out.dataset.map(ns)
    out["skill"] = (out.score - out.no_skill) / (1 - out.no_skill)
    return out


def matrix(scores: pd.DataFrame, selection: str, dims: List[int], value: str = "skill",
           exclude: Iterable[str] = REFERENCE_ONLY) -> pd.DataFrame:
    """datasets x methods: `value` averaged over `dims`. Methods missing any (dataset, dim) are dropped."""
    s = scores[(scores.selection == selection) & scores.dim.isin(dims) & ~scores.method.isin(set(exclude))]
    counts = s.groupby(["method", "dataset"]).dim.nunique().unstack()
    complete = counts.index[(counts == len(dims)).all(axis=1) & (counts.notna().all(axis=1))]
    M = s[s.method.isin(complete)].groupby(["dataset", "method"])[value].mean().unstack()
    return M.dropna(axis=1)


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------

def holm(p: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p), dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def friedman_nemenyi(M: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Friedman test on a datasets x methods matrix (higher is better) and the Nemenyi critical difference."""
    n, k = M.shape
    ranks = M.rank(axis=1, ascending=False, method="average")
    stat, p = stats.friedmanchisquare(*[M[c].values for c in M.columns])
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return dict(n_datasets=n, n_methods=k, chi2=float(stat), p=float(p), cd=float(cd),
                mean_rank=ranks.mean().sort_values())


def wilcoxon_vs(M: pd.DataFrame, ref: str) -> pd.DataFrame:
    """ref vs. every other method: paired differences across datasets, Wilcoxon p, Holm-adjusted p."""
    rows = []
    for m in M.columns:
        if m == ref:
            continue
        d = M[ref] - M[m]
        p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
        rows.append(dict(method=m, mean_diff=d.mean(), median_diff=d.median(), wins=int((d > 0).sum()),
                         losses=int((d < 0).sum()), p=float(p)))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out.sort_values("mean_diff", ascending=False).reset_index(drop=True)


def tost(diff: np.ndarray, margin: float) -> dict:
    """Paired TOST (t-based): equivalence when both one-sided tests reject at the reported p."""
    diff = np.asarray(diff, float)
    n = len(diff)
    m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
    p_low = 1 - stats.t.cdf((m + margin) / se, n - 1)
    p_up = stats.t.cdf((m - margin) / se, n - 1)
    ci = stats.t.interval(0.90, n - 1, loc=m, scale=se)
    return dict(mean_diff=m, margin=margin, p=float(max(p_low, p_up)), ci90=(float(ci[0]), float(ci[1])))


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 0, level: float = 0.95):
    """Percentile CI of the mean, resampling datasets."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

def _md(df: pd.DataFrame, index: bool = True) -> str:
    """A Markdown table (no tabulate dependency)."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
    rows = [" | ".join(map(str, d.columns)), " | ".join("---" for _ in d.columns)]
    rows += [" | ".join(fmt(v) for v in r) for r in d.itertuples(index=False)]
    return "\n".join(f"| {r} |" for r in rows)


def _latex(df: pd.DataFrame, path: str, fmt: str = "{:.3f}") -> None:
    """A minimal booktabs table (no jinja2 dependency)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["\\begin{tabular}{l" + "r" * len(df.columns) + "}", "\\toprule", " & ".join(cols) + " \\\\", "\\midrule"]
    for idx, row in df.iterrows():
        cells = [str(idx).replace("_", "\\_")]
        for v in row:
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                         else ("--" if isinstance(v, (float, np.floating)) else str(v).replace("_", "\\_")))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def analyze(df: pd.DataFrame, outdir: str, ref: str = "she", dim_sets: Optional[Dict[str, List[int]]] = None,
            tost_margins=(0.02, 0.05), equivalence_to: Iterable[str] = ("scarf", "pmds", "pca")) -> str:
    """Run every analysis, write CSV/LaTeX tables to `outdir`, and return a Markdown summary."""
    os.makedirs(outdir, exist_ok=True)
    df = label_methods(df)
    scores = selected_scores(df)
    scores.to_csv(os.path.join(outdir, "selected_scores.csv"), index=False)
    all_dims = sorted(d for d in scores.dim.unique() if d > 0)
    common = [d for d in all_dims
              if scores[(scores.dim == d)].dataset.nunique() == df.dataset.nunique()]
    dim_sets = dim_sets or dict({"dims_" + "-".join(map(str, common)): common}, **{f"dim_{d}": [d] for d in all_dims})
    md = ["# Benchmark analysis", "",
          f"Datasets: {df.dataset.nunique()}; reference method: `{ref}`; dims used for the headline: {common}.", ""]
    for selection in SELECTIONS:
        for name, dims in dim_sets.items():
            M = matrix(scores, selection, dims)
            if ref not in M or M.shape[0] < 5 or M.shape[1] < 3:
                continue
            tag = f"{selection}_{name}"
            fr = friedman_nemenyi(M)
            W = wilcoxon_vs(M, ref)
            boot = pd.DataFrame({m: bootstrap_ci(M[m].values) for m in M.columns}, index=["ci_low", "ci_high"]).T
            summary = pd.DataFrame({"mean_skill": M.mean(), "mean_rank": fr["mean_rank"]}).join(boot)
            summary = summary.sort_values("mean_rank")
            summary.to_csv(os.path.join(outdir, f"summary_{tag}.csv"))
            W.to_csv(os.path.join(outdir, f"wilcoxon_{tag}.csv"), index=False)
            M.to_csv(os.path.join(outdir, f"skill_{tag}.csv"))
            _latex(summary.rename_axis("method"), os.path.join(outdir, f"summary_{tag}.tex"))
            if name.startswith("dims_"):
                md += [f"## Selection: {selection}; {name}", "",
                       f"Friedman chi2 = {fr['chi2']:.1f}, p = {fr['p']:.2g} ({fr['n_methods']} methods, "
                       f"{fr['n_datasets']} datasets); Nemenyi CD = {fr['cd']:.2f} ranks.", "",
                       _md(summary.round(3).rename_axis('method')), "",
                       f"`{ref}` vs. each method (positive = `{ref}` better; Wilcoxon over datasets, Holm):", "",
                       _md(W.round(4), index=False), ""]
                eq = []
                for m in equivalence_to:
                    if m in M:
                        for margin in tost_margins:
                            t = tost((M[ref] - M[m]).values, margin)
                            eq.append(dict(vs=m, margin=margin, mean_diff=t["mean_diff"], ci90_low=t["ci90"][0],
                                           ci90_high=t["ci90"][1], p_tost=t["p"]))
                if eq:
                    E = pd.DataFrame(eq)
                    E.to_csv(os.path.join(outdir, f"tost_{tag}.csv"), index=False)
                    md += [f"Equivalence (TOST on the skill scale):", "", _md(E.round(4), index=False), ""]
    text = "\n".join(md)
    with open(os.path.join(outdir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text
