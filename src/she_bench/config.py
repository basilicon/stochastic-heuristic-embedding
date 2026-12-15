"""
Experiment configs (YAML) and their expansion into a deterministic list of jobs.

A job is one (dataset, seed, method, settings, latent dimension) on either the outer split
("outer": fit on the training half, evaluate on the test half) or one inner fold of the outer
training half ("inner": used for nested selection). Configs and jobs are plain dicts so they
can be written to and read from JSON.

`protocol: development` (method development, e.g. the heuristic study) runs every method on the
inner folds only, so the outer test halves stay unseen until a design is frozen and run under the
default `protocol: benchmark`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from typing import Dict, Iterable, List, Optional

import yaml

from she.heuristics import InvalidConfiguration, parse_heuristics

from .data import dataset_shape
from .methods import DIM_FREE, METHODS, NEURAL, max_latent_dim

LARGE_N = 1000      # datasets with at least this many samples use `seeds_large`

DEFAULTS = dict(
    results_root="results_bench",
    seeds=[0, 1, 2],
    seeds_large=[0],
    dims=[2, 4, 8, 16, 32, 64, 96, 128],
    test_size=0.5,
    classifiers=["knn", "svm", "mlp", "gbdt"],
    tune_classifiers=True,     # small grids chosen by CV on the training embedding (evaluation.GRIDS)
    quality=True,
    save_embeddings=False,     # True: save every outer embedding
    save_embeddings_dims=[2],  # ... or only these latent dims (2-D embeddings for figures)
    standardize=True,          # False only for the scale-invariance experiment
    timing=dict(warmup=False, repeats=1),   # warm-up fit (untimed) and repeated timed fits
    nested=dict(enabled=False, folds=3, methods=[]),
    protocol="benchmark",      # or "development": inner folds only (see the module docstring)
)
PROTOCOLS = ("benchmark", "development")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in cfg.items():
        if k in ("nested", "timing"):
            out[k].update(v or {})
        else:
            out[k] = v
    out["results_root"] = os.environ.get("SHE_RESULTS_ROOT", out["results_root"])
    out["config_path"] = os.path.abspath(path)
    if out["protocol"] not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    for m in out["methods"]:
        if m["name"] not in METHODS:
            raise KeyError(f"config method '{m['name']}' is not registered")
    return out


def expand_grid(grid: Optional[dict]) -> List[dict]:
    """Cartesian product of a {param: [values]} grid (scalars count as one value)."""
    if not grid:
        return [{}]
    keys = sorted(grid)
    vals = [v if isinstance(v, list) else [v] for v in (grid[k] for k in keys)]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def method_configs(entry: dict) -> List[dict]:
    """Settings of one config entry: fixed `params` merged with each point of `grid`."""
    base = entry.get("params", {}) or {}
    out = []
    for point in expand_grid(entry.get("grid")):
        p = dict(base)
        p.update(point)
        out.append(p)
    return out


def _sizes(n: int, test_size: float, folds: int):
    n_test = math.ceil(n * test_size)
    n_train = n - n_test
    n_inner_train = n_train - math.ceil(n_train / folds)
    return n_train, n_inner_train


def valid(method: str, params: dict, dim: Optional[int], n_fit: int, n_features: int) -> bool:
    """Whether a setting is defined for this data (degenerate SHE settings and oversized dims are excluded)."""
    if dim is not None:
        if dim >= n_fit - 1 or dim > max_latent_dim(method, n_fit, n_features):
            return False
    if method == "she":
        N = params["set_size"]
        return all(h.is_valid(N, dim, n_features) for h in parse_heuristics(params["heuristic"])) and N <= n_fit
    if method == "she_kl":
        from she.anchored import check_anchored     # optional exploratory module
        try:
            check_anchored(params.get("heuristic", "mst_length"), params.get("set_size", 3))
        except InvalidConfiguration:
            return False
        return params.get("set_size", 3) < n_fit
    return True


def job_id(spec: dict) -> str:
    key = {k: spec[k] for k in ("kind", "dataset", "seed", "fold", "method", "params", "dim")}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def device_class(method: str) -> str:
    return "gpu" if method in NEURAL else "cpu"


def expand_jobs(cfg: dict) -> List[dict]:
    """Every job of an experiment, in a fixed order (dataset, seed, kind, fold, method, settings, dim)."""
    jobs = []
    nested = cfg["nested"]
    folds = nested["folds"]
    dev = cfg.get("protocol", "benchmark") == "development"
    # Nested selection chooses among all settings of a method, across all of its config entries.
    n_settings = {}
    for entry in cfg["methods"]:
        n_settings[entry["name"]] = n_settings.get(entry["name"], 0) + len(method_configs(entry))
    for ds in cfg["datasets"]:
        n, d = dataset_shape(ds)
        n_train, n_inner = _sizes(n, cfg["test_size"], folds)
        n_fit = n_inner if (nested["enabled"] or dev) else n_train      # same dims for outer and inner jobs
        seeds = cfg["seeds_large"] if n >= LARGE_N else cfg["seeds"]
        for seed in seeds:
            if dev:
                splits = [("inner", f) for f in range(folds)]
            else:
                splits = [("outer", None)] + ([("inner", f) for f in range(folds)] if nested["enabled"] else [])
            for kind, fold in splits:
                for entry in cfg["methods"]:
                    name = entry["name"]
                    settings = method_configs(entry)
                    if (kind == "inner" and not dev
                            and (name not in nested["methods"] or n_settings[name] < 2)):
                        continue
                    dims = [None] if name in DIM_FREE else entry.get("dims", cfg["dims"])
                    for params in settings:
                        for dim in dims:
                            if not valid(name, params, dim, n_fit, d):
                                continue
                            spec = dict(experiment=cfg["experiment"], kind=kind, dataset=ds, seed=seed, fold=fold,
                                        method=name, params=params, dim=dim)
                            spec["id"] = job_id(spec)
                            spec["device"] = device_class(name)
                            jobs.append(spec)
    return jobs


def result_path(cfg: dict, spec: dict) -> str:
    return os.path.join(cfg["results_root"], cfg["experiment"], spec["kind"], spec["dataset"], spec["method"],
                        f"{spec['id']}.json")


def select(jobs: Iterable[dict], kind: Optional[str] = None, device: Optional[str] = None,
           datasets: Optional[List[str]] = None, methods: Optional[List[str]] = None) -> List[int]:
    """Indices of the jobs matching the filters."""
    return [i for i, j in enumerate(jobs)
            if (kind is None or j["kind"] == kind) and (device is None or j["device"] == device)
            and (datasets is None or j["dataset"] in datasets) and (methods is None or j["method"] in methods)]
