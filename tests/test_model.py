"""Behavior of the SHE estimator."""
import numpy as np
import pytest
from sklearn.datasets import make_swiss_roll

from she import SHE, InvalidConfiguration, standardize

import torch


@pytest.fixture(scope="module")
def roll():
    X, _ = make_swiss_roll(400, noise=0.05, random_state=0)
    X = (X - X.mean(0)) / X.std(0)
    return X.astype(np.float32)


def test_standardize():
    z = standardize(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert z.mean().abs() < 1e-6 and (z.std(unbiased=False) - 1).abs() < 1e-6


@pytest.mark.parametrize("b", [2, 4, 16])
def test_batch_correlation_identity_and_gradient(b):
    gen = torch.Generator().manual_seed(7)
    x, y = torch.randn(2, b, dtype=torch.float64, generator=gen)
    y.requires_grad_()
    loss = (standardize(y) - standardize(x)).square().mean()
    expected = 2 * (1 - torch.corrcoef(torch.stack([x, y]))[0, 1])
    torch.testing.assert_close(loss, expected, atol=1e-12, rtol=1e-12)
    grad = torch.autograd.grad(loss, y)[0].norm().item()
    if b == 2:
        assert grad < 1e-12
    else:
        assert grad > 1e-6


def test_fit_transform_shapes_and_history(roll):
    m = SHE("greedy_path", set_size=5, sets_per_batch=16, latent_dim=2, epochs=20, device="cpu").fit(roll)
    Z = m.transform(roll)
    assert Z.shape == (400, 2) and np.isfinite(Z).all()
    assert m.history_ and all(np.isfinite([r["loss"], r["grad_norm"]]).all() for r in m.history_)


def test_loss_decreases(roll):
    # Single-batch losses are noisy, so compare the mean of the first and last fifth of training.
    m = SHE("pairwise", set_size=2, sets_per_batch=16, latent_dim=2, epochs=200, device="cpu", record_every=1).fit(roll)
    loss = np.array([r["loss"] for r in m.history_])
    q = len(loss) // 5
    assert loss[-q:].mean() < 0.85 * loss[:q].mean()


def test_determinism(roll):
    a = SHE("mst_length", set_size=4, epochs=5, seed=3, device="cpu").fit_transform(roll)
    b = SHE("mst_length", set_size=4, epochs=5, seed=3, device="cpu").fit_transform(roll)
    c = SHE("mst_length", set_size=4, epochs=5, seed=4, device="cpu").fit_transform(roll)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_untrained_control_matches_initialization(roll):
    """epochs = 0 gives the randomly initialized encoder with the same seed (untrained control)."""
    untrained = SHE("greedy_path", set_size=5, epochs=0, seed=7, device="cpu").fit(roll)
    trained = SHE("greedy_path", set_size=5, epochs=10, seed=7, device="cpu").fit(roll)
    assert untrained.history_ == []
    assert not np.allclose(untrained.transform(roll), trained.transform(roll))


@pytest.mark.parametrize("kw", [
    dict(heuristic="cosine_coherence", set_size=2),
    dict(heuristic="log_volume", set_size=4, latent_dim=2),
    dict(heuristic="pairwise", set_size=3),
])
def test_invalid_configurations_raise(roll, kw):
    with pytest.raises(InvalidConfiguration):
        SHE(epochs=1, device="cpu", **kw).fit(roll)


def test_b2_warns(roll):
    with pytest.warns(UserWarning, match="sets_per_batch = 2"):
        SHE("pairwise", set_size=2, sets_per_batch=2, epochs=1, device="cpu").fit(roll)


def test_schedule_uses_training_size():
    s = SHE(set_size=8, sets_per_batch=16, subsampling=0.25, epochs=200).schedule(n_train=36)
    assert s == dict(batches_per_epoch=1, batches_per_step=1, steps_per_epoch=1, total_steps=200)
    s = SHE(set_size=2, sets_per_batch=4, subsampling=0.25, epochs=10).schedule(n_train=3900)
    assert s["batches_per_epoch"] == 122 and s["batches_per_step"] == 32 and s["total_steps"] == 40


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_cuda_runs(roll):
    Z = SHE("log_volume", set_size=3, latent_dim=2, epochs=3, device="cuda").fit_transform(roll)
    assert Z.shape == (400, 2)


# --- local sampling and learning-rate schedule ------------------------------------------------

def test_local_sampling_sets_are_distinct_and_local(roll):
    from she.sampling import knn_graph, sample_local, sample_uniform
    X = torch.as_tensor(roll)
    nbrs = knn_graph(X, 10)
    assert nbrs.shape == (400, 10) and not (nbrs == torch.arange(400)[:, None]).any()
    gen = torch.Generator().manual_seed(0)
    D = torch.cdist(X, X)
    spread = {}
    for mode in ["knn_walk", "knn_tree"]:
        idx = sample_local(nbrs, 500, 8, mode, gen)
        assert all(len(set(r.tolist())) == 8 for r in idx)          # no repeats within a set
        spread[mode] = D[idx[:, :, None], idx[:, None, :]].amax(dim=(1, 2)).mean()
    uni = sample_uniform(400, 500, 8, gen, "cpu")
    spread["uniform"] = D[uni[:, :, None], uni[:, None, :]].amax(dim=(1, 2)).mean()
    assert spread["knn_tree"] < 0.5 * spread["uniform"] and spread["knn_walk"] < spread["uniform"]


def test_local_sampling_when_set_exceeds_neighborhood():
    from she.sampling import sample_local
    nbrs = torch.tensor([[1], [0], [3], [2]])                      # two isolated pairs
    idx = sample_local(nbrs, 50, 4, "knn_walk", torch.Generator().manual_seed(0))
    assert all(sorted(r.tolist()) == [0, 1, 2, 3] for r in idx)     # falls back to unused random points


@pytest.mark.parametrize("sampling", ["knn_walk", "knn_tree"])
def test_she_local_fit(roll, sampling):
    m = SHE("mst_length", set_size=5, sampling=sampling, epochs=5, device="cpu").fit(roll)
    assert m.transform(roll).shape == (400, 2) and m.knn_graph_ is None


def test_cosine_schedule_reaches_zero(roll):
    m = SHE("pairwise", set_size=2, epochs=30, lr_schedule="cosine", record_every=1, device="cpu").fit(roll)
    lrs = [r["lr"] for r in m.history_]
    assert lrs[0] == pytest.approx(1e-3) and lrs[-1] < 1e-5 and all(a >= b for a, b in zip(lrs, lrs[1:]))


# --- chimeras and geodesic heuristics ---------------------------------------------------------

def test_single_heuristic_as_list_matches_string(roll):
    kw = dict(set_size=5, sets_per_batch=16, latent_dim=2, epochs=5, device="cpu", seed=3)
    a = SHE("mst_length", **kw).fit_transform(roll)
    b = SHE(["mst_length"], **kw).fit_transform(roll)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("weights", [None, [2.0, 1.0], "uncertainty"])
def test_chimera_fits_and_records_each_loss(roll, weights):
    m = SHE("mst_length+mst_ratio", weights=weights, set_size=5, sets_per_batch=16, latent_dim=2,
            epochs=10, device="cpu").fit(roll)
    assert np.isfinite(m.transform(roll)).all()
    rec = m.history_[-1]
    assert {"loss_mst_length", "loss_mst_ratio"} <= set(rec)
    if weights == "uncertainty":
        assert set(m.weights_) == {"mst_length", "mst_ratio"} and all(w > 0 for w in m.weights_.values())


def test_chimera_rejects_bad_weights(roll):
    with pytest.raises(ValueError):
        SHE("mst_length+mst_ratio", weights=[1.0], set_size=5, epochs=1, device="cpu").fit(roll)
    with pytest.raises(InvalidConfiguration):
        SHE("pairwise+mst_length", set_size=2, epochs=1, device="cpu").fit(roll)


def test_geodesic_heuristic_fits(roll):
    m = SHE("geodesic_mst+mst_ratio", set_size=5, sets_per_batch=16, latent_dim=2, epochs=10, geo_knn=8,
            device="cpu").fit(roll)
    assert np.isfinite(m.transform(roll)).all() and m.geodesic_info_["components"] >= 1


def test_geodesic_distances_on_a_path():
    from she.sampling import geodesic_distances
    t = torch.linspace(0, 3 * np.pi, 200)
    X = torch.stack([torch.cos(t), torch.sin(t), 0.1 * t], 1)           # helix: geodesic >> chord
    G, info = geodesic_distances(X, 4)
    arc = float(torch.linalg.norm(X[1:] - X[:-1], dim=1).sum())
    assert info["components"] == 1 and abs(float(G[0, -1]) - arc) / arc < 1e-3      # kNN skip edges cut the arc slightly
    assert float(G[0, -1]) > 3 * float(torch.linalg.norm(X[0] - X[-1]))


@pytest.mark.parametrize("graph", ["knn", "mutual", "epsilon"])
def test_geodesic_graph_types_follow_a_helix(graph):
    from she.sampling import geodesic_distances
    t = torch.linspace(0, 3 * np.pi, 300)
    X = torch.stack([torch.cos(t), torch.sin(t), 0.1 * t], 1)
    G, info = geodesic_distances(X, 6, graph)
    arc = float(torch.linalg.norm(X[1:] - X[:-1], dim=1).sum())
    assert info["components"] == 1 and abs(float(G[0, -1]) - arc) / arc < 1e-2
    with pytest.raises(ValueError):
        geodesic_distances(X, 6, "radius")


def test_sparse_sampling_order_and_large_population():
    import torch
    from she.sampling import sample_uniform_sparse

    def draw(m, b, n):
        return sample_uniform_sparse(m, b, n, torch.Generator().manual_seed(42), "cpu")

    # All ordered pairs, including both orientations, should be equally likely.
    pairs = draw(3, 12000, 2)
    assert torch.equal(pairs, draw(3, 12000, 2))
    unique, counts = torch.unique(pairs, dim=0, return_counts=True)
    assert len(unique) == 6 and (unique[:, 0] != unique[:, 1]).all()
    assert (counts - 2000).abs().max() < 200
    for m in (10, 10**10):
        x = draw(m, 32, 10)
        assert (x >= 0).all() and (x < m).all()
        assert (x.sort(dim=1).values.diff(dim=1) > 0).all()
