"""Correctness of the SHE heuristics, including their degenerate cases."""
import math

import pytest
import torch

from she.heuristics import (HEURISTICS, InvalidConfiguration, get_heuristic, greedy_path_order,
                            log_simplex_volume, mst_edges)

torch.manual_seed(0)


def random_sets(B=64, N=5, D=20, requires_grad=False):
    return torch.randn(B, N, D, dtype=torch.float64, requires_grad=requires_grad)


# --- validity rules ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", [n for n in HEURISTICS if n != "pairwise"])
def test_set_heuristics_reject_pairs(name):
    with pytest.raises(InvalidConfiguration):
        HEURISTICS[name].check(2, latent_dim=8, input_dim=100)


def test_pairwise_only_accepts_pairs():
    HEURISTICS["pairwise"].check(2, 2, 100)
    with pytest.raises(InvalidConfiguration):
        HEURISTICS["pairwise"].check(3, 2, 100)


def test_volume_requires_room_for_the_simplex():
    h = HEURISTICS["log_volume"]
    assert h.is_valid(3, latent_dim=2, input_dim=100)       # triangle in the plane
    assert not h.is_valid(4, latent_dim=2, input_dim=100)   # tetrahedron in the plane is flat
    assert h.is_valid(9, latent_dim=8, input_dim=100)
    assert not h.is_valid(10, latent_dim=8, input_dim=100)


def test_legacy_names():
    assert get_heuristic("shortest_path").name == "greedy_path"
    assert get_heuristic("distance_to_mean").name == "distance_to_centroid"
    with pytest.raises(KeyError):
        get_heuristic("simplex_volume")


def test_coherence_at_two_points_is_numerically_zero():
    """Why N = 2 is excluded: the two centered vectors cancel exactly."""
    X = random_sets(N=2)
    v, _ = HEURISTICS["cosine_coherence"].fn(X, X)
    assert v.abs().max() < 1e-12


# --- known values -----------------------------------------------------------------------------

def test_pairwise_value():
    X = torch.tensor([[[0.0, 0.0], [3.0, 4.0]]])
    v, _ = HEURISTICS["pairwise"](X, X)
    assert v.item() == pytest.approx(5.0)


def test_greedy_path_on_a_line():
    # Points at 0, 3, 1, 10 on a line, path starts at 0: 0 -> 1 -> 3 -> 10, length 10.
    X = torch.tensor([[[0.0], [3.0], [1.0], [10.0]]])
    assert greedy_path_order(X).tolist() == [[0, 2, 1, 3]]
    v, _ = HEURISTICS["greedy_path"](X, X)
    assert v.item() == pytest.approx(10.0)


def test_mst_of_unit_square():
    X = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    u, v = mst_edges(X)
    assert u.shape == (1, 3)
    val, _ = HEURISTICS["mst_length"](X, X)
    assert val.item() == pytest.approx(3.0)


def test_mst_matches_scipy():
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import squareform, pdist
    X = random_sets(B=20, N=8, D=5)
    val, _ = HEURISTICS["mst_length"](X, X)
    for b in range(20):
        ref = minimum_spanning_tree(squareform(pdist(X[b].numpy()))).sum()
        assert val[b].item() == pytest.approx(ref, rel=1e-9)


def test_distance_to_centroid():
    X = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]]])
    v, _ = HEURISTICS["distance_to_centroid"](X, X)
    assert v.item() == pytest.approx(6.0)


def test_coherence_extremes():
    # Three points symmetric around the centroid: coherence 0. Two coincident + one apart: 1/3.
    sym = torch.tensor([[[1.0, 0.0], [-0.5, math.sqrt(3) / 2], [-0.5, -math.sqrt(3) / 2]]], dtype=torch.float64)
    v, _ = HEURISTICS["cosine_coherence"](sym, sym)
    assert v.item() == pytest.approx(0.0, abs=1e-12)
    lop = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [3.0, 0.0]]], dtype=torch.float64)
    v, _ = HEURISTICS["cosine_coherence"](lop, lop)
    assert v.item() == pytest.approx(1 / 3)


def test_log_volume_known_simplices():
    tri = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)
    assert log_simplex_volume(tri).item() == pytest.approx(math.log(0.5), abs=1e-5)
    tet = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]], dtype=torch.float64)
    assert log_simplex_volume(tet).item() == pytest.approx(math.log(1 / 6), abs=1e-5)
    # A triangle embedded in 50 dimensions has the same area
    tri50 = torch.zeros(1, 3, 50, dtype=torch.float64)
    tri50[0, 1, 7], tri50[0, 2, 31] = 1.0, 1.0
    assert log_simplex_volume(tri50).item() == pytest.approx(math.log(0.5), abs=1e-5)


# --- every valid configuration produces a learning signal -------------------------------------

@pytest.mark.parametrize("name,N,U", [
    ("pairwise", 2, 2), ("greedy_path", 3, 2), ("greedy_path", 10, 8), ("mst_length", 5, 2),
    ("distance_to_centroid", 3, 2), ("cosine_coherence", 3, 2), ("cosine_coherence", 8, 16),
    ("log_volume", 3, 2), ("log_volume", 5, 4),
])
def test_values_vary_and_gradients_flow(name, N, U):
    h = HEURISTICS[name]
    h.check(N, U, 20)
    X = random_sets(N=N, D=20)
    Z = random_sets(N=N, D=U, requires_grad=True)
    v_in, v_out = h(X, Z)
    assert torch.isfinite(v_in).all() and torch.isfinite(v_out).all()
    assert v_in.std() > 1e-3 * v_in.abs().mean().clamp_min(1e-12)   # not constant across sets
    v_out.sum().backward()
    assert torch.isfinite(Z.grad).all() and Z.grad.abs().max() > 1e-6


def test_structure_is_chosen_in_input_space():
    """Path order and MST edges come from X, so a permuted latent space does not change them."""
    X = random_sets(B=8, N=6, D=10)
    Z = torch.flip(X, dims=[1])[:, :, :3]
    order = greedy_path_order(X)
    _, v_out = HEURISTICS["greedy_path"](X, Z)
    P = torch.gather(Z, 1, order.unsqueeze(-1).expand(-1, -1, 3))
    expected = torch.linalg.norm(P[:, 1:] - P[:, :-1], dim=-1).sum(dim=-1)
    assert torch.allclose(v_out, expected)


# --- shape, geodesic and chimera heuristics ---------------------------------------------------

from she.heuristics import effective_rank, parse_heuristics  # noqa: E402


@pytest.mark.parametrize("name", ["mst_ratio", "effective_rank", "cosine_coherence"])
def test_shape_heuristics_are_scale_free(name):
    X = random_sets(B=16, N=6, D=10)
    a, _ = HEURISTICS[name](X, X)
    b, _ = HEURISTICS[name](3.7 * X + 2.0, X)
    assert torch.allclose(a, b, atol=1e-6)


def test_effective_rank_known_sets():
    line = torch.linspace(0, 1, 5, dtype=torch.float64)[None, :, None] * torch.ones(1, 1, 4, dtype=torch.float64)
    assert effective_rank(line).item() == pytest.approx(1.0, abs=1e-6)
    simplex = torch.eye(4, dtype=torch.float64)[None]           # regular tetrahedron: 3 equal directions
    assert effective_rank(simplex).item() == pytest.approx(3.0, abs=1e-6)


def test_geodesic_heuristics_reduce_to_euclidean_with_euclidean_distances():
    X = random_sets(B=16, N=6, D=10)
    Z = random_sets(B=16, N=6, D=3)
    DX = torch.cdist(X, X)
    for geo, euc in [("geodesic_mst", "mst_length"), ("geodesic_path", "greedy_path")]:
        g_in, g_out = HEURISTICS[geo](X, Z, DX)
        e_in, e_out = HEURISTICS[euc](X, Z)
        assert torch.allclose(g_in, e_in) and torch.allclose(g_out, e_out)


def test_geodesic_heuristics_need_input_distances():
    X = random_sets(B=4, N=4, D=5)
    with pytest.raises(ValueError):
        HEURISTICS["geodesic_mst"](X, X)


@pytest.mark.parametrize("name", ["mst_ratio", "effective_rank", "geodesic_mst", "geodesic_path"])
def test_new_heuristics_vary_and_give_gradients(name):
    X = random_sets(N=6, D=20)
    Z = random_sets(N=6, D=3, requires_grad=True)
    v_in, v_out = HEURISTICS[name](X, Z, torch.cdist(X, X))
    assert v_in.std() > 1e-3 * v_in.abs().mean()
    v_out.sum().backward()
    assert torch.isfinite(Z.grad).all() and Z.grad.abs().max() > 1e-6


def test_parse_heuristics():
    assert [h.name for h in parse_heuristics("mst_length+mst_ratio")] == ["mst_length", "mst_ratio"]
    assert [h.name for h in parse_heuristics(["shortest_path", "effective_rank"])] == ["greedy_path", "effective_rank"]
    with pytest.raises(ValueError):
        parse_heuristics("mst_length+mst_length")


# --- exploratory spectral heuristics ------------------------------------------------------

SPECTRAL = ["log_angular_volume", "log_sphericity", "axis_alignment", "subspace_alignment",
            "log_angular_volume_sym", "log_centroid_angular_volume", "participation_ratio",
            "kernel_logdet", "fiedler_value"]


@pytest.mark.parametrize("name", SPECTRAL)
def test_spectral_heuristics_are_scale_and_isometry_invariant(name):
    S = random_sets(N=6, D=8)
    Q = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))[0]
    f = lambda T: HEURISTICS[name].fn(T, T)[0]
    assert torch.allclose(f(3.7 * S), f(S), atol=1e-9)
    assert torch.allclose(f(S @ Q + 5.0), f(S), atol=1e-9)
    Z = S.clone().requires_grad_()
    f(Z).sum().backward()
    assert torch.isfinite(Z.grad).all()


def test_spectral_heuristics_known_values():
    from she.heuristics import axis_alignment, fiedler_value, participation_ratio, subspace_alignment
    S = random_sets(N=6, D=8)
    assert torch.allclose(subspace_alignment(S, 1), axis_alignment(S) ** 2)
    tetra = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float64)[None]
    assert participation_ratio(tetra).item() == pytest.approx(3.0)
    clumps = torch.cat([0.01 * torch.randn(1, 3, 8), 5 + 0.01 * torch.randn(1, 3, 8)], 1).double()
    assert fiedler_value(clumps).item() < 1e-6
    assert not HEURISTICS["subspace_alignment"].is_valid(6, latent_dim=2)
