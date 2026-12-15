"""Run one job: split, fit, embed, evaluate, and save a result file (skipped if it already exists)."""
from __future__ import annotations

import os
import time
import traceback
from functools import lru_cache

import numpy as np

from .config import result_path
from .data import inner_split, load_dataset, outer_split, split_name
from .evaluation import baselines, classify, collapse, quality
from .io import atomic_json, atomic_npz, provenance
from .methods import InvalidForData, make_method
from .synthetic import is_synthetic, synthetic_metrics


@lru_cache(maxsize=8)
def _outer(dataset: str, seed: int, test_size: float, standardize: bool):
    t0 = time.perf_counter()
    X, y = load_dataset(dataset)
    t1 = time.perf_counter()
    s = outer_split(X, y, seed, test_size, standardize)
    # Preprocessing cost: reading the data, and splitting + standardizing it
    s.prep = dict(load_sec=t1 - t0, split_scale_sec=time.perf_counter() - t1)
    return s


def get_split(cfg: dict, spec: dict):
    if cfg.get("protocol") == "development" and spec["kind"] != "inner":
        raise RuntimeError("the development protocol never evaluates on the outer test half")
    s = _outer(spec["dataset"], spec["seed"], cfg["test_size"], cfg["standardize"])
    if spec["kind"] == "inner":
        t0 = time.perf_counter()
        prep = s.prep
        s = inner_split(s, spec["fold"], cfg["nested"]["folds"], spec["seed"], cfg["standardize"])
        s.prep = dict(prep, inner_split_scale_sec=time.perf_counter() - t0)
    return s


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _fit_timed(cfg, spec, dim, device, s):
    """Fit (optionally after an untimed warm-up and with repeats) and embed both parts; returns method, embeddings, timing."""
    make = lambda: make_method(spec["method"], dim, spec["seed"], device=device, **spec["params"])
    timing = cfg["timing"]
    if timing["warmup"]:
        # JIT compilation, CUDA context and cuDNN autotuning happen here, outside the timed fits
        make().fit(s.X_train[: min(len(s.X_train), 64)])
    fits, transforms = [], []
    for _ in range(max(1, timing["repeats"])):
        method = make()
        _sync()
        t0 = time.perf_counter()
        method.fit(s.X_train)
        _sync()
        t1 = time.perf_counter()
        Z_train, Z_test = method.transform(s.X_train), method.transform(s.X_test)
        _sync()
        t2 = time.perf_counter()
        fits.append(t1 - t0)
        transforms.append(t2 - t1)
    timing_out = dict(fit_sec=float(np.median(fits)), transform_sec=float(np.median(transforms)))
    if len(fits) > 1:
        timing_out.update(fit_sec_all=fits, transform_sec_all=transforms)
    return method, Z_train, Z_test, timing_out


def run_job(cfg: dict, spec: dict, device: str | None = None, force: bool = False) -> str:
    """Returns 'done', 'skipped', 'invalid' or 'failed'."""
    path = result_path(cfg, spec)
    if os.path.exists(path) and not force:
        return "skipped"
    record = dict(spec=spec, provenance=provenance(), started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    try:
        s = get_split(cfg, spec)
        dim = spec["dim"] if spec["dim"] is not None else s.X_train.shape[1]
        method, Z_train, Z_test, record["timing"] = _fit_timed(cfg, spec, dim, device, s)
        record["timing"].update(s.prep)
        if not (np.isfinite(Z_train).all() and np.isfinite(Z_test).all()):
            raise FloatingPointError("embedding contains NaN or inf")
        record["metrics"] = classify(Z_train, s.y_train, Z_test, s.y_test, cfg["classifiers"], spec["seed"],
                                     tune=cfg["tune_classifiers"])
        record["reference"] = baselines(s.y_train, s.y_test)
        record["n_train"], record["n_test"] = len(s.y_train), len(s.y_test)
        # Development runs score their inner validation folds as fully as benchmark runs score the test half
        if spec["kind"] == "outer" or cfg.get("protocol") == "development":
            record["collapse"] = collapse(Z_train)
            if cfg["quality"] and spec["dim"] is not None:
                record["quality"] = quality(s.X_test, Z_test, seed=spec["seed"])
            base = split_name(spec["dataset"])[0]
            if is_synthetic(base) and spec["dim"] is not None:
                record["synthetic"] = synthetic_metrics(base, s.train_idx, s.test_idx, Z_train, Z_test)
            if cfg["save_embeddings"] or spec["dim"] in (cfg["save_embeddings_dims"] or []):
                atomic_npz(path.replace(".json", ".npz"), Z_train=Z_train, Z_test=Z_test,
                           train_idx=s.train_idx, test_idx=s.test_idx)
        if hasattr(method, "diagnostics"):
            record["diagnostics"] = method.diagnostics()
        record["status"] = "done"
    except InvalidForData as e:
        record.update(status="invalid", error=str(e))
    except Exception as e:  # keep going with the other jobs; the error is saved next to the results
        record.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        atomic_json(record, path.replace(".json", ".error.json"))
        return "failed"
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    atomic_json(record, path)
    err = path.replace(".json", ".error.json")
    if os.path.exists(err):
        os.remove(err)
    return record["status"]
