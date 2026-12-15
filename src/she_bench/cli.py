"""
she-bench command line.

  she-bench prepare CONFIG                           load and verify every dataset once (builds caches)
  she-bench count   CONFIG [filters]                 how many jobs, and how many are finished
  she-bench chunks  CONFIG --per-task N -o FILE [filters] [--all]
                                                     job indices for a SLURM array, one task per line (pending only)
  she-bench run     CONFIG (--jobs I [I ...] | --chunk-file FILE --task T) [--device cuda]
  she-bench collect CONFIG [-o results.csv]          one row per finished job x classifier
  she-bench analyze CONFIG [-o DIR] [--ref she]      selection, Friedman/Nemenyi, Wilcoxon-Holm, TOST, CIs

Filters: --kind outer|inner, --device-class gpu|cpu, --datasets ..., --methods ...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

from .config import expand_jobs, load_config, result_path, select


def _filters(p):
    p.add_argument("--kind", choices=["outer", "inner"])
    p.add_argument("--device-class", choices=["gpu", "cpu"])
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--methods", nargs="+")


def _selected(cfg, args):
    jobs = expand_jobs(cfg)
    return jobs, select(jobs, args.kind, args.device_class, args.datasets, args.methods)


def cmd_count(cfg, args):
    jobs, idx = _selected(cfg, args)
    done = sum(os.path.exists(result_path(cfg, jobs[i])) for i in idx)
    by = {}
    for i in idx:
        key = (jobs[i]["kind"], jobs[i]["method"])
        by[key] = by.get(key, 0) + 1
    for (kind, m), c in sorted(by.items()):
        print(f"  {kind:5s} {m:18s} {c:7d}")
    print(f"{len(idx)} jobs selected ({len(jobs)} in total), {done} finished, {len(idx) - done} pending")


def cmd_chunks(cfg, args):
    jobs, idx = _selected(cfg, args)
    if not args.all:
        idx = [i for i in idx if not os.path.exists(result_path(cfg, jobs[i]))]
    lines = [" ".join(map(str, idx[k:k + args.per_task])) for k in range(0, len(idx), args.per_task)]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    print(f"{len(idx)} jobs in {len(lines)} tasks -> {args.output}")


def cmd_run(cfg, args):
    from .runner import run_job
    jobs = expand_jobs(cfg)
    if args.chunk_file:
        with open(args.chunk_file) as f:
            lines = f.read().splitlines()
        indices = [int(t) for t in lines[args.task].split()]
    else:
        indices = args.jobs
    counts = {}
    for n, i in enumerate(indices):
        spec = jobs[i]
        t = time.time()
        status = run_job(cfg, spec, device=args.device, force=args.force)
        counts[status] = counts.get(status, 0) + 1
        print(f"[{n + 1}/{len(indices)}] job {i} {spec['kind']} {spec['dataset']} seed={spec['seed']} "
              f"fold={spec['fold']} {spec['method']} {json.dumps(spec['params'], sort_keys=True)} dim={spec['dim']}: "
              f"{status} ({time.time() - t:.1f}s)", flush=True)
    print("summary:", counts)
    if counts.get("failed"):
        sys.exit(1)


def cmd_prepare(cfg, args):
    """Load (and verify) every dataset of the config once, so the parsed-CSV caches exist before jobs start."""
    from .data import load_dataset
    for ds in cfg["datasets"]:
        t = time.time()
        X, y = load_dataset(ds)
        print(f"{ds:45s} {X.shape} classes={len(set(y.tolist()))} ({time.time() - t:.1f}s)", flush=True)


def cmd_collect(cfg, args):
    import pandas as pd
    root = os.path.join(cfg["results_root"], cfg["experiment"])
    rows = []
    for path in glob.glob(os.path.join(root, "*", "*", "*", "*.json")):
        if path.endswith(".error.json"):
            continue
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        if r.get("status") != "done":
            continue
        s = r["spec"]
        base = dict(kind=s["kind"], dataset=s["dataset"], seed=s["seed"], fold=s["fold"], method=s["method"],
                    params=json.dumps(s["params"], sort_keys=True), dim=s["dim"], job_id=s["id"],
                    fit_sec=r["timing"]["fit_sec"], transform_sec=r["timing"]["transform_sec"],
                    gpu=r["provenance"].get("gpu"), host=r["provenance"].get("host"))
        base.update({f"param_{k}": v for k, v in s["params"].items()})
        base.update({k: v for k, v in r["timing"].items() if k.endswith("_sec") and k not in base})
        base.update(r.get("reference", {}))
        base.update(r.get("quality", {}))
        base.update({f"collapse_{k}": v for k, v in r.get("collapse", {}).items()})
        base.update(r.get("synthetic", {}))
        if not r["metrics"]:                       # e.g. timing runs without classifiers
            rows.append(dict(base, classifier=None))
        for clf, m in r["metrics"].items():
            m = {k: (json.dumps(v, sort_keys=True) if isinstance(v, dict) else v) for k, v in m.items()}
            rows.append(dict(base, classifier=clf, **m))
    df = pd.DataFrame(rows)
    out = args.output or os.path.join(root, "results.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} rows from {df['job_id'].nunique() if len(df) else 0} jobs -> {out}")


def cmd_analyze(cfg, args):
    import pandas as pd
    from .analysis import analyze
    root = os.path.join(cfg["results_root"], cfg["experiment"])
    df = pd.read_csv(args.results or os.path.join(root, "results.csv"), low_memory=False)
    text = analyze(df, args.output or os.path.join(root, "analysis"), ref=args.ref)
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="she-bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("config")
    p = sub.add_parser("count"); p.add_argument("config"); _filters(p)
    p = sub.add_parser("chunks"); p.add_argument("config"); _filters(p)
    p.add_argument("--per-task", type=int, default=50); p.add_argument("-o", "--output", required=True)
    p.add_argument("--all", action="store_true", help="include finished jobs")
    p = sub.add_parser("run"); p.add_argument("config")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--jobs", type=int, nargs="+"); g.add_argument("--chunk-file")
    p.add_argument("--task", type=int, help="line of --chunk-file (0-based; e.g. $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--device", default=None, help="torch device for neural methods (default: cuda if available)")
    p.add_argument("--force", action="store_true", help="rerun jobs that already have results")
    p = sub.add_parser("collect"); p.add_argument("config"); p.add_argument("-o", "--output")
    p = sub.add_parser("analyze"); p.add_argument("config"); p.add_argument("-o", "--output")
    p.add_argument("--results", help="results.csv (default: the experiment's collected table)")
    p.add_argument("--ref", default="she", help="reference method for the pairwise tests")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    dict(prepare=cmd_prepare, count=cmd_count, chunks=cmd_chunks, run=cmd_run, collect=cmd_collect,
         analyze=cmd_analyze)[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
