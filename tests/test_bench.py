"""Benchmark pipeline: data protocol, job expansion, runner, collect and selection on toy data."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml

from she_bench import data as data_mod
from she_bench.cli import main
from she_bench.config import expand_jobs, load_config, result_path, valid
from she_bench.data import inner_split, outer_split
from she_bench.selection import select


@pytest.fixture()
def toy_root(tmp_path, monkeypatch):
    """Two small headerless datasets (the format that once lost a row) and a results folder."""
    rng = np.random.default_rng(0)
    for name, n in [("toy_a", 60), ("toy_b", 48)]:
        X = rng.normal(size=(n, 12))
        y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(int)
        d = tmp_path / "data" / name
        d.mkdir(parents=True)
        np.savetxt(d / "X.csv", X, delimiter=",")
        np.savetxt(d / "y.csv", y, fmt="%d")
    monkeypatch.setenv("SHE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("SHE_RESULTS_ROOT", str(tmp_path / "results"))
    data_mod._load_csv_dataset.cache_clear()
    return tmp_path


def write_cfg(tmp_path, **kw):
    cfg = dict(experiment="t", datasets=["toy_a", "toy_b"], seeds=[0], dims=[2, 4], classifiers=["knn", "svm"],
               nested=dict(enabled=True, folds=3, methods=["she"]),
               methods=[dict(name="raw"), dict(name="pca"), dict(name="untrained"),
                        dict(name="she", params=dict(epochs=3), grid=dict(heuristic=["greedy_path", "log_volume"],
                                                                         set_size=[3], sets_per_batch=[4])),
                        dict(name="she", params=dict(epochs=3, heuristic="pairwise", set_size=2, sets_per_batch=4))])
    cfg.update(kw)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_headerless_csv_keeps_first_row(toy_root):
    X, y = data_mod.load_dataset("toy_a")
    assert X.shape == (60, 12) and len(y) == 60


def test_split_is_stratified_and_scaled_on_train_only(toy_root):
    X, y = data_mod.load_dataset("toy_a")
    s = outer_split(X, y, seed=1)
    assert len(s.y_train) == 30 and abs(s.y_train.mean() - s.y_test.mean()) < 0.1
    assert np.allclose(s.X_train.mean(0), 0, atol=1e-5) and not np.allclose(s.X_test.mean(0), 0, atol=1e-3)
    assert set(s.train_idx).isdisjoint(s.test_idx)
    inner = inner_split(s, fold=0, n_folds=3, seed=1)
    assert set(inner.train_idx) | set(inner.test_idx) == set(s.train_idx)


def test_validity_rules():
    assert not valid("she", dict(heuristic="cosine_coherence", set_size=2), 2, 30, 100)
    assert not valid("she", dict(heuristic="log_volume", set_size=5), 2, 30, 100)
    assert valid("she", dict(heuristic="log_volume", set_size=3), 2, 30, 100)
    assert not valid("pca", {}, 32, 30, 100)          # more dims than training samples
    assert not valid("tsne", {}, 4, 300, 100)


def test_expansion_is_deterministic_and_covers_nested(toy_root):
    cfg = load_config(write_cfg(toy_root))
    a, b = expand_jobs(cfg), expand_jobs(cfg)
    assert [j["id"] for j in a] == [j["id"] for j in b]
    assert len({j["id"] for j in a}) == len(a)
    inner = [j for j in a if j["kind"] == "inner"]
    # both SHE entries (grid and pairwise) take part in nested selection: 3 settings x 2 dims x 3 folds x 2 datasets
    assert len(inner) == 3 * 2 * 3 * 2               # log_volume N = 3 is valid at U = 2 and 4
    assert {j["device"] for j in a if j["method"] == "she"} == {"gpu"}


def test_run_resume_collect_select(toy_root, capsys):
    path = write_cfg(toy_root)
    cfg = load_config(path)
    jobs = expand_jobs(cfg)
    main(["run", path, "--jobs", *map(str, range(len(jobs))), "--device", "cpu"])
    assert all(os.path.exists(result_path(cfg, j)) for j in jobs)
    rec = json.load(open(result_path(cfg, jobs[1])))
    assert rec["status"] == "done" and "git_commit" in rec["provenance"] and "auprc" in rec["metrics"]["knn"]
    main(["run", path, "--jobs", "0", "1"])
    assert "skipped" in capsys.readouterr().out
    main(["collect", path])
    df = pd.read_csv(os.path.join(cfg["results_root"], "t", "results.csv"))
    sel = select(df)
    she = sel[sel.method == "she"]
    assert set(she.selection) == {"nested", "lodo", "median", "oracle"}
    assert (she.groupby("selection").size() == 4).all()     # 2 datasets x 2 dims
    assert set(sel[sel.method == "pca"].selection) == {"fixed"}


# --- synthetic manifolds and input variants ---------------------------------------------------

def test_synthetic_datasets():
    from she_bench.synthetic import generate, get_manifold
    for name, shape in [("syn_swiss_roll_n400_eta0.02_pad10", (400, 13)), ("syn_rings_n300_eta0_pad0", (300, 3)),
                        ("syn_hyper_d4_D12_n200_eta0_pad0", (200, 12)), ("syn_flat_torus_n200_eta0_pad0", (200, 4))]:
        X, y, Z, Xc = generate(name)
        assert X.shape == shape and len(y) == len(Z) == len(Xc) and np.isfinite(X).all()
        assert np.bincount(y).min() > 0
    # swiss roll geodesic between the two ends of the spiral at equal height = spiral arc length
    G = get_manifold("swiss_roll").geodesic(np.array([[0.0, 0.5], [1.0, 0.5]]))
    t = 1.5 * np.pi * (1 + 2 * np.linspace(0, 1, 100001))
    P = np.column_stack([t * np.cos(t), t * np.sin(t)])
    assert G[0, 1] == pytest.approx(np.linalg.norm(np.diff(P, axis=0), axis=1).sum(), rel=1e-6)
    # the hole is respected
    Z = get_manifold("swiss_roll_hole").sample(2000, np.random.RandomState(0))
    assert (((Z[:, 0] - 1 / 3) / (1 / 6)) ** 2 + ((Z[:, 1] - 0.5) / (4 / 21)) ** 2 >= 1).all()


def test_variants_and_unstandardized_split(toy_root):
    X, _ = data_mod.load_dataset("toy_a")
    assert np.allclose(data_mod.load_dataset("toy_a@x100")[0], 100 * X, rtol=1e-5)
    f = data_mod.load_dataset("toy_a@aniso0")[0] / X
    assert np.allclose(f, f[0], rtol=1e-4) and f[0].max() / f[0].min() > 10
    s = outer_split(X, data_mod.load_dataset("toy_a")[1], seed=0, standardize=False)
    assert np.allclose(s.X_train, X[s.train_idx])


# --- new baselines and evaluation pieces ------------------------------------------------------

def test_stress():
    from she_bench.evaluation import normalized_stress
    d = np.array([1.0, 2.0, 3.0, 4.0])
    assert normalized_stress(d, 7 * d) == pytest.approx(0.0, abs=1e-12)    # scale-free
    assert normalized_stress(d, d[::-1]) > 0.3


@pytest.mark.parametrize("name", ["vae", "ptsne"])
def test_new_neural_baselines(name):
    from she_bench.methods import make_method
    from sklearn.datasets import make_swiss_roll
    X = make_swiss_roll(300, random_state=0)[0].astype(np.float32)
    X = (X - X.mean(0)) / X.std(0)
    m = make_method(name, 2, 0, device="cpu", epochs=20).fit(X)
    Z = m.transform(X)
    assert Z.shape == (300, 2) and np.isfinite(Z).all()
    assert m.history_[-1]["loss"] < m.history_[0]["loss"]


def test_tuned_classifiers_choose_from_grid():
    from she_bench.evaluation import GRIDS, classify
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(80, 3))
    y = (Z[:, 0] > 0).astype(int)
    out = classify(Z[:40], y[:40], Z[40:], y[40:], ["knn", "svm"], seed=0, tune=True)
    assert out["knn"]["chosen"]["n_neighbors"] in GRIDS["knn"]["n_neighbors"]
    assert out["svm"]["auprc"] > 0.8
    # a rare class with a single training member still works (KFold fallback)
    y3 = y.copy(); y3[0] = 2; y3[41] = 2
    classify(Z[:40], y3[:40], Z[40:], y3[40:], ["knn"], seed=0, tune=True)


def test_rotated_synthetic_is_isometric_and_high_dimensional():
    from scipy.spatial.distance import pdist
    from she_bench.synthetic import generate
    X, y, Z, Xc = generate("syn_s_curve_n300_eta0_rot50")
    assert X.shape == (300, 50) and np.allclose(pdist(X), pdist(Xc), atol=1e-6)
    Xn = generate("syn_s_curve_n300_eta0.02_rot50")[0]
    # noise of the same total size as in 3-D: per-feature sigma shrinks by sqrt(3/50)
    assert np.linalg.norm(Xn - X, axis=1).mean() < 1.5 * np.linalg.norm(
        generate("syn_s_curve_n300_eta0.02_pad0")[0] - generate("syn_s_curve_n300_eta0_pad0")[0], axis=1).mean()


def test_cache_survives_concurrent_writers_and_corruption(toy_root):
    import glob
    X0, _ = data_mod.load_dataset("toy_b")
    cache = glob.glob(str(toy_root / "data" / "_cache" / "she_bench" / "toy_b_*.npz"))[0]
    open(cache, "wb").write(b"truncated")            # a half-written / unreadable cache file
    data_mod._load_csv_dataset.cache_clear()
    X1, _ = data_mod.load_dataset("toy_b")            # falls back to the CSVs and rewrites the cache
    assert np.array_equal(X0, X1)
    assert not glob.glob(str(toy_root / "data" / "_cache" / "she_bench" / "*.part"))


def test_development_protocol_never_touches_the_test_half(toy_root):
    from she_bench.runner import get_split
    path = write_cfg(toy_root, protocol="development", nested=dict(enabled=False, folds=3),
                     methods=[dict(name="pca"),
                              dict(name="she", params=dict(epochs=2, set_size=3, sets_per_batch=4),
                                   grid=dict(heuristic=["mst_length+mst_ratio", "geodesic_mst"]))])
    cfg = load_config(path)
    jobs = expand_jobs(cfg)
    assert jobs and {j["kind"] for j in jobs} == {"inner"} and {j["fold"] for j in jobs} == {0, 1, 2}
    for j in jobs[:3]:
        s = get_split(cfg, j)
        outer = outer_split(*data_mod.load_dataset(j["dataset"]), seed=j["seed"])
        assert set(s.train_idx) | set(s.test_idx) <= set(outer.train_idx)
    with pytest.raises(RuntimeError):
        get_split(cfg, dict(jobs[0], kind="outer", fold=None))
    main(["run", path, "--jobs", *map(str, range(len(jobs))), "--device", "cpu"])
    rec = json.load(open(result_path(cfg, jobs[-1])))
    assert rec["status"] == "done" and "quality" in rec


def test_chimera_validity():
    assert valid("she", dict(heuristic="mst_length+effective_rank", set_size=5), 2, 30, 100)
    assert not valid("she", dict(heuristic="mst_length+log_volume", set_size=5), 2, 30, 100)   # flat simplex in 2-D


def test_isomap_unrolls_a_clean_s_curve_and_embeds_new_points():
    from she_bench.methods import make_method
    from sklearn.datasets import make_s_curve
    from scipy.stats import spearmanr
    X, t = make_s_curve(600, noise=0.0, random_state=0)
    X = ((X - X.mean(0)) / X.std(0)).astype(np.float32)
    m = make_method("isomap", 2, 0, n_neighbors=10).fit(X[:400])
    Z = m.transform(X[400:])
    assert Z.shape == (200, 2) and max(abs(spearmanr(Z[:, i], t[400:]).statistic) for i in range(2)) > 0.95


def test_geodesic_pmds_uses_graph_distances():
    from she_bench.methods import make_method
    from sklearn.datasets import make_s_curve
    from scipy.stats import spearmanr
    X, t = make_s_curve(500, noise=0.0, random_state=0)
    X = ((X - X.mean(0)) / X.std(0)).astype(np.float32)
    m = make_method("pmds", 2, 0, device="cpu", epochs=150, geo_graph="knn", geo_knn=8).fit(X[:400])
    assert m.G is None and m.geodesic_info_["components"] == 1
    Z = m.transform(X[400:])
    assert max(abs(spearmanr(Z[:, i], t[400:]).statistic) for i in range(2)) > 0.9


def test_encoder_width_does_not_shrink_with_input_size():
    from she.encoders import hidden_width, mlp_encoder
    assert hidden_width(3, 2, 128) == 128 and hidden_width(5000, 2, 128) == 128 and hidden_width(3, 100, 128) == 200
    assert mlp_encoder(3, 2)[0].out_features == 128


def test_hyperbolic_maps_match_ganea_et_al():
    """exp/log maps at the origin (curvature -1) are inverses, and the Poincare distance equals the
    Mobius-addition form d(u, v) = 2 artanh(||(-u) (+) v||) of Ganea et al. (2018)."""
    import torch
    from she_bench.methods import _poincare_dist, expmap0, logmap0
    torch.manual_seed(0)
    v = torch.randn(50, 3, dtype=torch.float64)
    z = expmap0(v, eps=0.0)
    assert (z.norm(dim=1) < 1).all()
    assert torch.allclose(logmap0(z), v, atol=1e-6)

    def mobius_add(x, y):
        xy, x2, y2 = (x * y).sum(-1, keepdim=True), (x * x).sum(-1, keepdim=True), (y * y).sum(-1, keepdim=True)
        return ((1 + 2 * xy + y2) * x + (1 - x2) * y) / (1 + 2 * xy + x2 * y2)

    u, w = 0.6 * torch.tanh(torch.randn(20, 3, dtype=torch.float64)), 0.6 * torch.tanh(torch.randn(20, 3, dtype=torch.float64))
    D = _poincare_dist(u, w)
    ref = torch.stack([2 * torch.atanh(mobius_add(-u[i:i + 1], w).norm(dim=-1)) for i in range(20)])
    assert torch.allclose(D, ref, atol=1e-4)
