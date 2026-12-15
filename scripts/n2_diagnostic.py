"""
What does SHE learn with cosine coherence at N = 2, where the heuristic is zero in exact arithmetic?

The configuration is reproduced exactly as before (float32, B = 16, N = 2) by temporarily allowing
N = 2 for cosine coherence, and compared with Pairwise SHE (same B, N) and the untrained encoder
(same initialization). Recorded per run: the largest |F| over the input sets, the loss and gradient
norm during training, the relative parameter change, how much the embedding moved away from the
untrained one, and the downstream test score with the benchmark's tuned classifiers.

    python scripts/n2_diagnostic.py [--out "latex/Revision 1/generated"] [--from-csv]

The raw per-run values are saved to n2_runs.csv in --out; --from-csv rebuilds the table and macros from it.
"""
from __future__ import annotations

import argparse
import dataclasses
import os

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from she import SHE
from she import heuristics as H
from she.sampling import sample_uniform
from she_bench.data import DATASETS, load_dataset, outer_split
from she_bench.evaluation import classify

DATA = ["leukemia_golub", "lymphoma_alizadeh", "GDS4516", "isolet"]
CLASSIFIERS = ["knn", "svm", "mlp", "gbdt"]


def primary(metrics, ds):
    m = DATASETS[ds].metric
    return float(np.mean([v[m] for v in metrics.values()]))


def run(ds, U=8, seed=0, epochs=800):
    X, y = load_dataset(ds)
    s = outer_split(X, y, seed)
    # The original degenerate setting: allow N = 2 for cosine coherence (rejected by the library now)
    H.HEURISTICS["cosine_coherence"] = dataclasses.replace(H.HEURISTICS["cosine_coherence"], min_n=2)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(s.X_train)
    idx = sample_uniform(len(Xt), 4096, 2, gen, Xt.device)
    f_coh = H.HEURISTICS["cosine_coherence"].fn(Xt[idx], Xt[idx])[0]
    # The rounding residue is not independent of geometry: it is correlated with the pair distance
    dist = torch.linalg.norm(Xt[idx][:, 0] - Xt[idx][:, 1], dim=-1)
    rho_noise = float(spearmanr(f_coh.numpy(), dist.numpy()).statistic)
    out = {}
    base = SHE("pairwise", set_size=2, sets_per_batch=16, latent_dim=U, epochs=0, seed=seed).fit(s.X_train)
    theta0 = torch.cat([p.detach().flatten() for p in base.encoder_.parameters()]).cpu()
    Z0 = base.transform(s.X_test)
    for name, h in [("untrained", None), ("coherence_n2", "cosine_coherence"), ("pairwise", "pairwise")]:
        if h is None:
            m, Ztr, Zte = base, base.transform(s.X_train), Z0
        else:
            m = SHE(h, set_size=2, sets_per_batch=16, latent_dim=U, epochs=epochs, seed=seed, record_every=50).fit(s.X_train)
            Ztr, Zte = m.transform(s.X_train), m.transform(s.X_test)
        theta = torch.cat([p.detach().flatten() for p in m.encoder_.parameters()]).cpu()
        hist = getattr(m, "history_", [])
        out[name] = dict(
            score=primary(classify(Ztr, s.y_train, Zte, s.y_test, CLASSIFIERS, seed, tune=True), ds),
            rel_change=float((theta - theta0).norm() / theta0.norm()),
            moved=float(1 - spearmanr(pdist(Z0), pdist(Zte)).statistic),
            loss=float(np.mean([r["loss"] for r in hist[-10:]])) if hist else float("nan"),
            grad=float(np.median([r["grad_norm"] for r in hist])) if hist else float("nan"))
    H.HEURISTICS["cosine_coherence"] = dataclasses.replace(H.HEURISTICS["cosine_coherence"], min_n=3)
    return float(f_coh.abs().max()), rho_noise, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("latex", "Revision 1", "generated"))
    ap.add_argument("--from-csv", action="store_true",
                    help="rebuild the table and macros from n2_runs.csv in --out instead of training again")
    a = ap.parse_args()
    csv = os.path.join(a.out, "n2_runs.csv")
    if a.from_csv:
        runs = pd.read_csv(csv)
    else:
        recs = []
        for ds in DATA:
            f, rho, out = run(ds)
            for name, r in out.items():
                recs.append(dict(dataset=ds, model=name, f_max=f, rho_noise=rho, **r))
            print(ds, f, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out.items()}, flush=True)
        runs = pd.DataFrame(recs)
        runs.to_csv(csv, index=False)
    write_assets(runs, a.out)


def write_assets(runs, out):
    lab = {"untrained": "Untrained encoder", "coherence_n2": "Cosine coherence, $N{=}2$", "pairwise": "Pairwise SHE"}
    fmt = lambda v, d=3: "--" if not np.isfinite(v) else f"{v:.{d}f}"
    rows = []
    for ds in DATA:
        for name in ["untrained", "coherence_n2", "pairwise"]:
            r = runs[(runs.dataset == ds) & (runs.model == name)].iloc[0]
            rows.append([DATASETS[ds].label, lab[name], f"{r['score']:.3f}", fmt(r["rel_change"]), fmt(r["moved"]),
                         fmt(r["loss"]), fmt(r["grad"], 2)])
    with open(os.path.join(out, "tab_n2_training.tex"), "w", encoding="utf-8") as fh:
        fh.write("% Generated by scripts/n2_diagnostic.py\n")
        fh.write(" & ".join(["Dataset", "Model", "Score", r"$\|\Delta\theta\|/\|\theta_0\|$",
                             r"$1-\rho$ vs.\ untrained", "Final loss", r"Grad.\ norm"]) + " \\\\\n\\midrule\n")
        fh.write("\n".join(" & ".join(r) + " \\\\" for r in rows) + "\n")
    per_ds = runs.groupby("dataset")[["f_max", "rho_noise"]].first()
    mant, exp = f"{per_ds.f_max.max():.1e}".split("e")
    coh = runs[runs.model == "coherence_n2"].loss
    pair = runs[runs.model == "pairwise"].loss
    macros = {"CoherenceNTwoMaxFloat": mant + r"\times10^{" + str(int(exp)) + "}",
              "CoherenceNoiseRhoLow": f"{per_ds.rho_noise.min():.2f}",
              "CoherenceNoiseRhoHigh": f"{per_ds.rho_noise.max():.2f}"}
    # Final losses and the batch correlation they correspond to: the loss is 2 (1 - r)
    for k, v in [("CoherenceNTwoLossLow", coh.min()), ("CoherenceNTwoLossHigh", coh.max()),
                 ("CoherenceNTwoCorrLow", 1 - coh.max() / 2), ("CoherenceNTwoCorrHigh", 1 - coh.min() / 2),
                 ("PairwiseNTwoLossLow", pair.min()), ("PairwiseNTwoLossHigh", pair.max())]:
        macros[k] = f"{v:.2f}"
    with open(os.path.join(out, "numbers_n2.tex"), "w", encoding="utf-8") as fh:
        fh.write("% Generated by scripts/n2_diagnostic.py\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("max |F_coh| at N=2 (float32):", per_ds.f_max.max())


if __name__ == "__main__":
    main()
