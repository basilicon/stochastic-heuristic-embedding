"""
Geometric heuristics for Stochastic Heuristic Embedding.

A heuristic maps each of B point sets of size N to one scalar. SHE trains an encoder so that the
batch-standardized heuristic values of the encoded sets match those of the input sets.

Every heuristic is evaluated jointly on the input sets X (B, N, D) and their encodings Z (B, N, U),
because two of them (greedy path, MST) select a discrete structure (an ordering or a set of edges).
That structure is always chosen in the *input* space without gradients, and the same structure is
then measured in both spaces; gradients flow through the latent edge lengths only.

Heuristics fall into three groups:
  size      values that grow with the set's distances (pairwise, greedy path, MST, centroid distance,
            log volume); mostly redundant with plain distance matching;
  shape     scale-free values (cosine coherence, MST ratio, effective rank) that describe how the
            set is arranged rather than how large it is;
  geodesic  size heuristics whose input-space values use shortest-path distances along the training
            kNN graph (`input_distances=True`; the model supplies them as `DX`), while the latent
            values stay Euclidean, so the encoder is asked to unfold curved data.
Several heuristics can be combined in one loss (a "chimera"; see `parse_heuristics`).

Each heuristic declares the set sizes for which it is well defined (`check`). Degenerate settings
are rejected rather than silently producing noise, e.g. cosine coherence at N = 2 (the two centered
vectors are exactly opposite, so the value is 0 up to rounding) or simplex volume with N - 1 > U
(the latent simplex is flat, so its volume is 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch

Tensor = torch.Tensor


class InvalidConfiguration(ValueError):
    """A heuristic is not defined (or degenerate) for the requested set size / dimensions."""


# ---------------------------------------------------------------------------------------------
# Discrete structure selection (input space, no gradients)
# ---------------------------------------------------------------------------------------------

@torch.no_grad()
def greedy_path_order(X: Tensor | None, dist: Tensor | None = None) -> Tensor:
    """Greedy nearest-neighbor ordering of each set, starting from its first point. Returns (B, N) indices.
    Uses the sets' distance matrices `dist` (B, N, N) when given, else Euclidean distances of X."""
    dist = torch.cdist(X, X) if dist is None else dist
    B, N, _ = dist.shape
    dev = dist.device
    order = torch.zeros((B, N), dtype=torch.long, device=dev)
    visited = torch.zeros((B, N), dtype=torch.bool, device=dev)
    rows = torch.arange(B, device=dev)
    current = torch.zeros(B, dtype=torch.long, device=dev)
    visited[rows, current] = True
    for step in range(1, N):
        d = dist[rows, current].masked_fill(visited, float("inf"))
        current = d.argmin(dim=1)
        order[:, step] = current
        visited[rows, current] = True
    return order


@torch.no_grad()
def mst_edges(X: Tensor | None, dist: Tensor | None = None) -> Tuple[Tensor, Tensor]:
    """Minimum spanning tree of each set (Prim's algorithm, batched). Returns (u, v), each (B, N-1).
    Uses the sets' distance matrices `dist` (B, N, N) when given, else Euclidean distances of X."""
    dist = torch.cdist(X, X) if dist is None else dist
    B, N, _ = dist.shape
    dev = dist.device
    rows = torch.arange(B, device=dev)
    in_tree = torch.zeros((B, N), dtype=torch.bool, device=dev)
    in_tree[:, 0] = True
    best = dist[:, 0, :].clone()
    parent = torch.zeros((B, N), dtype=torch.long, device=dev)
    u = torch.zeros((B, N - 1), dtype=torch.long, device=dev)
    v = torch.zeros((B, N - 1), dtype=torch.long, device=dev)
    for step in range(1, N):
        nxt = best.masked_fill(in_tree, float("inf")).argmin(dim=1)
        u[:, step - 1] = parent[rows, nxt]
        v[:, step - 1] = nxt
        in_tree[rows, nxt] = True
        d_new = dist[rows, nxt]
        closer = (d_new < best) & ~in_tree
        parent = torch.where(closer, nxt.unsqueeze(1), parent)
        best = torch.minimum(best, d_new)
    return u, v


def _gather_points(S: Tensor, idx: Tensor) -> Tensor:
    return torch.gather(S, 1, idx.unsqueeze(-1).expand(*idx.shape, S.shape[-1]))


def _edge_length_sum(S: Tensor, u: Tensor, v: Tensor) -> Tensor:
    return torch.linalg.norm(_gather_points(S, u) - _gather_points(S, v), dim=-1).sum(dim=-1)


# ---------------------------------------------------------------------------------------------
# Heuristic values (differentiable in Z)
# ---------------------------------------------------------------------------------------------

def _pairwise(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return torch.linalg.norm(X[:, 0] - X[:, 1], dim=-1), torch.linalg.norm(Z[:, 0] - Z[:, 1], dim=-1)


def _greedy_path(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    order = greedy_path_order(X)

    def length(S: Tensor) -> Tensor:
        P = _gather_points(S, order)
        return torch.linalg.norm(P[:, 1:] - P[:, :-1], dim=-1).sum(dim=-1)

    return length(X), length(Z)


def _mst_length(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    u, v = mst_edges(X)
    return _edge_length_sum(X, u, v), _edge_length_sum(Z, u, v)


def _distance_to_centroid(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    def f(S: Tensor) -> Tensor:
        return torch.linalg.norm(S - S.mean(dim=1, keepdim=True), dim=-1).sum(dim=-1)

    return f(X), f(Z)


def _cosine_coherence(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    def f(S: Tensor) -> Tensor:
        C = S - S.mean(dim=1, keepdim=True)
        unit = C / (torch.linalg.norm(C, dim=-1, keepdim=True) + 1e-12)
        return torch.linalg.norm(unit.mean(dim=1), dim=-1)

    return f(X), f(Z)


def log_simplex_volume(S: Tensor, ridge: float = 1e-6) -> Tensor:
    """
    Log of the (N-1)-dimensional volume of each simplex: 0.5 * logdet(G) - log((N-1)!), with G the
    Gram matrix of the edge vectors from the first vertex. A ridge of `ridge * mean(diag G)` keeps
    the log-determinant finite for nearly flat simplices without hiding genuinely flat ones (those
    are excluded by `check`).
    """
    E = S[:, 1:] - S[:, :1]
    G = E @ E.transpose(1, 2)
    k = G.shape[-1]
    scale = G.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-30)
    G = G + (ridge * scale)[:, None, None] * torch.eye(k, device=S.device, dtype=S.dtype)
    return 0.5 * torch.linalg.slogdet(G).logabsdet - math.lgamma(k + 1)


def _log_volume(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return log_simplex_volume(X), log_simplex_volume(Z)


def _mean_pair_distance(S: Tensor) -> Tensor:
    N = S.shape[1]
    iu = torch.triu_indices(N, N, 1, device=S.device)
    D = torch.cdist(S, S)
    return D[:, iu[0], iu[1]].mean(dim=-1)


def _mst_ratio(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    """Input-space MST length / ((N-1) x mean pairwise distance): low for clustered sets, near 1 for even ones."""
    u, v = mst_edges(X)
    N = X.shape[1]

    def f(S: Tensor) -> Tensor:
        return _edge_length_sum(S, u, v) / ((N - 1) * _mean_pair_distance(S)).clamp_min(1e-12)

    return f(X), f(Z)


def effective_rank(S: Tensor, eps: float = 1e-12) -> Tensor:
    """exp(entropy) of the centered set's normalized covariance spectrum: 1 for a line, up to min(N-1, dim)."""
    C = S - S.mean(dim=1, keepdim=True)
    ev = torch.linalg.svdvals(C) ** 2
    p = ev / ev.sum(dim=-1, keepdim=True).clamp_min(eps)
    return torch.exp(-(p * torch.log(p.clamp_min(eps))).sum(dim=-1))


def _effective_rank(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return effective_rank(X), effective_rank(Z)


# Exploratory spectral heuristics (not part of the benchmark). All are scale-free.

def log_angular_volume(S: Tensor, ridge: float = 1e-6) -> Tensor:
    """
    Half the log-determinant of the Gram matrix of the *unit* edge vectors from the first point:
    log volume minus the log edge lengths (<= 0 by Hadamard's inequality; 0 for orthogonal edges).
    Measures how spread out the edge directions are; depends on which point is the anchor.
    """
    E = S[:, 1:] - S[:, :1]
    E = E / torch.linalg.norm(E, dim=-1, keepdim=True).clamp_min(1e-12)
    G = E @ E.transpose(1, 2)
    k = G.shape[-1]
    G = G + ridge * torch.eye(k, device=S.device, dtype=S.dtype)
    return 0.5 * torch.linalg.slogdet(G).logabsdet


def _log_angular_volume(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return log_angular_volume(X), log_angular_volume(Z)


def log_sphericity(S: Tensor, ridge: float = 1e-6) -> Tensor:
    """
    Anchor-free version: mean log of the N-1 non-zero eigenvalues of the centered set's Gram matrix, each
    divided by their mean (log of geometric / arithmetic mean; <= 0, and 0 for a regular simplex).
    """
    C = S - S.mean(dim=1, keepdim=True)
    ev = torch.linalg.eigvalsh(C @ C.transpose(1, 2))[:, 1:]        # drop the zero eigenvalue of centering
    p = ev / ev.mean(dim=-1, keepdim=True).clamp_min(1e-30)
    return torch.log(p.clamp_min(0) + ridge).mean(dim=-1)


def _log_sphericity(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return log_sphericity(X), log_sphericity(Z)


def axis_alignment(S: Tensor) -> Tensor:
    """
    |cos| of the angle between the principal directions of the set's first and second halves (an
    eigenvector heuristic that is comparable across spaces): 1 if both halves are stretched the same way.
    """
    h = S.shape[1] // 2

    def pc1(P: Tensor) -> Tensor:
        C = P - P.mean(dim=1, keepdim=True)
        return torch.linalg.svd(C, full_matrices=False).Vh[:, 0, :]

    return (pc1(S[:, :h]) * pc1(S[:, h:2 * h])).sum(dim=-1).abs()


def _axis_alignment(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return axis_alignment(X), axis_alignment(Z)


def _pair_sq_dist(S: Tensor) -> Tuple[Tensor, Tensor]:
    """Squared in-set distances (B, N, N) and each set's median off-diagonal squared distance (B, 1, 1)."""
    N = S.shape[1]
    D2 = torch.cdist(S, S).pow(2)
    iu = torch.triu_indices(N, N, 1, device=S.device)
    med = D2[:, iu[0], iu[1]].median(dim=-1).values.clamp_min(1e-12)
    return D2, med[:, None, None]


def kernel_logdet(S: Tensor, ridge: float = 1e-6) -> Tensor:
    """
    Log-determinant of the set's Gaussian kernel matrix exp(-d^2 / median d^2) (the log "diversity" of a
    determinantal point process): near 0 for evenly spread sets, very negative when points clump. The
    kernel weights near pairs far more than distant ones, so this is a local-density heuristic.
    """
    D2, med = _pair_sq_dist(S)
    K = torch.exp(-D2 / med)
    K = K + ridge * torch.eye(S.shape[1], device=S.device, dtype=S.dtype)
    return torch.linalg.slogdet(K).logabsdet


def _kernel_logdet(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return kernel_logdet(X), kernel_logdet(Z)


def fiedler_value(S: Tensor) -> Tensor:
    """
    Second-smallest eigenvalue of the normalized Laplacian of the set's self-tuning Gaussian kernel graph
    (W_ij = exp(-d_ij^2 / (s_i s_j)), s_i = distance to point i's 2nd nearest neighbor; Zelnik-Manor and
    Perona): near 0 when the set splits into clumps, larger when it is one piece.
    """
    D2, _ = _pair_sq_dist(S)
    s2 = D2.sort(dim=-1).values[:, :, min(2, S.shape[1] - 1)].clamp_min(1e-12)   # column 0 is the point itself
    W = torch.exp(-D2 / (s2[:, :, None] * s2[:, None, :]).sqrt())
    W = W - torch.diag_embed(torch.diagonal(W, dim1=1, dim2=2))
    d = W.sum(dim=-1).clamp_min(1e-12).rsqrt()
    L = torch.eye(S.shape[1], device=S.device, dtype=S.dtype) - d[:, :, None] * W * d[:, None, :]
    return torch.linalg.eigvalsh(L)[:, 1]


def _fiedler_value(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return fiedler_value(X), fiedler_value(Z)


def subspace_alignment(S: Tensor, k: int = 2) -> Tensor:
    """
    Mean squared cosine of the k principal angles between the top-k principal subspaces of the set's two
    halves (k = 1 gives axis_alignment squared). Needs dimension > k, or both subspaces fill the space.
    """
    h = S.shape[1] // 2

    def basis(P: Tensor) -> Tensor:
        C = P - P.mean(dim=1, keepdim=True)
        return torch.linalg.svd(C, full_matrices=False).Vh[:, :k, :]

    M = basis(S[:, :h]) @ basis(S[:, h:2 * h]).transpose(1, 2)        # (B, k, k); singular values = cosines
    return M.pow(2).sum(dim=(1, 2)) / k


def _subspace_alignment(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return subspace_alignment(X), subspace_alignment(Z)


def log_angular_volume_sym(S: Tensor, ridge: float = 1e-6) -> Tensor:
    """`log_angular_volume` averaged over every choice of anchor point, so it no longer depends on the order."""
    return torch.stack([log_angular_volume(torch.roll(S, -a, dims=1), ridge)
                        for a in range(S.shape[1])]).mean(dim=0)


def _log_angular_volume_sym(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return log_angular_volume_sym(X), log_angular_volume_sym(Z)


def log_centroid_angular_volume(S: Tensor, ridge: float = 1e-6) -> Tensor:
    """
    Anchor-free angular volume: half the summed log of the N-1 non-zero eigenvalues of the Gram matrix of
    the *unit* vectors from the centroid to each point (they span at most N-1 dimensions).
    """
    C = S - S.mean(dim=1, keepdim=True)
    C = C / torch.linalg.norm(C, dim=-1, keepdim=True).clamp_min(1e-12)
    ev = torch.linalg.eigvalsh(C @ C.transpose(1, 2))[:, 1:]
    return 0.5 * torch.log(ev.clamp_min(0) + ridge).sum(dim=-1)


def _log_centroid_angular_volume(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return log_centroid_angular_volume(X), log_centroid_angular_volume(Z)


def participation_ratio(S: Tensor, eps: float = 1e-12) -> Tensor:
    """(sum of covariance eigenvalues)^2 / sum of their squares: another scale-free effective dimension."""
    C = S - S.mean(dim=1, keepdim=True)
    ev = torch.linalg.svdvals(C) ** 2
    return ev.sum(dim=-1) ** 2 / ev.pow(2).sum(dim=-1).clamp_min(eps)


def _participation_ratio(X: Tensor, Z: Tensor, DX=None) -> Tuple[Tensor, Tensor]:
    return participation_ratio(X), participation_ratio(Z)


def _geodesic_mst(X: Tensor, Z: Tensor, DX: Tensor) -> Tuple[Tensor, Tensor]:
    """MST of the input-space geodesic distances DX: its geodesic length vs. the same edges' latent length."""
    u, v = mst_edges(None, dist=DX)
    rows = torch.arange(DX.shape[0], device=DX.device)[:, None]
    return DX[rows, u, v].sum(dim=-1), _edge_length_sum(Z, u, v)


def _geodesic_path(X: Tensor, Z: Tensor, DX: Tensor) -> Tuple[Tensor, Tensor]:
    """Greedy path chosen on the geodesic distances DX: its geodesic length vs. the same path's latent length."""
    order = greedy_path_order(None, dist=DX)
    rows = torch.arange(DX.shape[0], device=DX.device)[:, None]
    v_in = DX[rows, order[:, :-1], order[:, 1:]].sum(dim=-1)
    P = _gather_points(Z, order)
    return v_in, torch.linalg.norm(P[:, 1:] - P[:, :-1], dim=-1).sum(dim=-1)


# ---------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Heuristic:
    name: str
    fn: Callable[[Tensor, Tensor], Tuple[Tensor, Tensor]]
    min_n: int
    max_n: int | None = None          # fixed upper bound on N (pairwise: 2)
    simplex: bool = False             # requires N - 1 <= dimension of both spaces
    description: str = ""
    group: str = "size"               # size, shape or geodesic
    input_distances: bool = False     # needs the sets' input-space (geodesic) distance matrices DX
    min_dim: int = 0                  # both spaces need at least this many dimensions

    def check(self, n: int, latent_dim: int | None = None, input_dim: int | None = None) -> None:
        """Raise InvalidConfiguration if this heuristic is undefined or degenerate for these sizes."""
        if n < self.min_n:
            raise InvalidConfiguration(f"{self.name} needs N >= {self.min_n} (got N = {n})")
        if self.max_n is not None and n > self.max_n:
            raise InvalidConfiguration(f"{self.name} needs N <= {self.max_n} (got N = {n})")
        if self.simplex:
            for label, dim in (("latent", latent_dim), ("input", input_dim)):
                if dim is not None and n - 1 > dim:
                    raise InvalidConfiguration(
                        f"{self.name}: an (N-1)-simplex is flat in {dim} {label} dimensions (N = {n}); need N <= {dim + 1}")
        for label, dim in (("latent", latent_dim), ("input", input_dim)):
            if dim is not None and dim < self.min_dim:
                raise InvalidConfiguration(f"{self.name} needs >= {self.min_dim} {label} dimensions (got {dim})")

    def is_valid(self, n: int, latent_dim: int | None = None, input_dim: int | None = None) -> bool:
        try:
            self.check(n, latent_dim, input_dim)
            return True
        except InvalidConfiguration:
            return False

    def __call__(self, X: Tensor, Z: Tensor, DX: Tensor | None = None) -> Tuple[Tensor, Tensor]:
        """Heuristic values of the input sets X (B, N, D) and encoded sets Z (B, N, U); each (B,).
        DX (B, N, N): input-space distances within each set, required by the geodesic heuristics."""
        if self.input_distances and DX is None:
            raise ValueError(f"{self.name} needs the sets' input-space distance matrices (DX)")
        return self.fn(X, Z, DX)


HEURISTICS: Dict[str, Heuristic] = {h.name: h for h in [
    Heuristic("pairwise", _pairwise, min_n=2, max_n=2,
              description="Distance between the two points of each pair (Pairwise SHE)."),
    Heuristic("greedy_path", _greedy_path, min_n=3,
              description="Length of the greedy nearest-neighbor path from the first point; the order is "
                          "chosen in the input space."),
    Heuristic("mst_length", _mst_length, min_n=3,
              description="Total length of the input-space minimum spanning tree's edges."),
    Heuristic("distance_to_centroid", _distance_to_centroid, min_n=3,
              description="Sum of distances from each point to the set centroid."),
    Heuristic("cosine_coherence", _cosine_coherence, min_n=3, group="shape",
              description="Norm of the mean unit vector from the centroid to each point."),
    Heuristic("log_volume", _log_volume, min_n=3, simplex=True,
              description="Log (N-1)-dimensional volume of the simplex spanned by the set."),
    Heuristic("mst_ratio", _mst_ratio, min_n=3, group="shape",
              description="Input-space MST length over (N-1) times the mean pairwise distance (scale-free)."),
    Heuristic("effective_rank", _effective_rank, min_n=3, group="shape",
              description="exp(entropy) of the set's normalized covariance spectrum (scale-free)."),
    Heuristic("log_angular_volume", _log_angular_volume, min_n=3, simplex=True, group="shape",
              description="Exploratory: log det of the Gram matrix of unit edge vectors (log volume minus log edge lengths)."),
    Heuristic("log_sphericity", _log_sphericity, min_n=3, simplex=True, group="shape",
              description="Exploratory: mean log of the centered set's eigenvalues relative to their mean."),
    Heuristic("axis_alignment", _axis_alignment, min_n=6, group="shape",
              description="Exploratory: |cos| between the principal directions of the set's two halves."),
    Heuristic("subspace_alignment", _subspace_alignment, min_n=6, min_dim=3, group="shape",
              description="Exploratory: mean cos^2 of the principal angles between the two halves' top-2 subspaces."),
    Heuristic("log_angular_volume_sym", _log_angular_volume_sym, min_n=3, simplex=True, group="shape",
              description="Exploratory: log_angular_volume averaged over all anchor points."),
    Heuristic("log_centroid_angular_volume", _log_centroid_angular_volume, min_n=3, simplex=True, group="shape",
              description="Exploratory: log volume of the unit vectors from the centroid (anchor-free angular volume)."),
    Heuristic("participation_ratio", _participation_ratio, min_n=3, group="shape",
              description="Exploratory: (sum of covariance eigenvalues)^2 / sum of their squares."),
    Heuristic("kernel_logdet", _kernel_logdet, min_n=3, group="shape",
              description="Exploratory: log det of the Gaussian kernel matrix at the set's median bandwidth (DPP diversity)."),
    Heuristic("fiedler_value", _fiedler_value, min_n=4, group="shape",
              description="Exploratory: second eigenvalue of the normalized Laplacian of the set's Gaussian kernel graph."),
    Heuristic("geodesic_mst", _geodesic_mst, min_n=3, group="geodesic", input_distances=True,
              description="MST of the kNN-graph geodesic distances: geodesic length in the input, Euclidean "
                          "length of the same edges in the latent space."),
    Heuristic("geodesic_path", _geodesic_path, min_n=3, group="geodesic", input_distances=True,
              description="Greedy path on the kNN-graph geodesic distances: geodesic length in the input, "
                          "Euclidean length of the same path in the latent space."),
]}

# Renamed heuristics from the submitted paper's code (same definition, clearer name). The old
# raw-volume heuristic is intentionally not mapped: log_volume behaves differently.
LEGACY_NAMES = {"shortest_path": "greedy_path", "distance_to_mean": "distance_to_centroid"}


def parse_heuristics(spec) -> List[Heuristic]:
    """One heuristic or a chimera: a name, "a+b+c", or a list of names. Duplicates are rejected."""
    names = spec.split("+") if isinstance(spec, str) else list(spec)
    hs = [get_heuristic(n.strip()) for n in names]
    if not hs:
        raise ValueError("no heuristic given")
    if len({h.name for h in hs}) != len(hs):
        raise ValueError(f"duplicate heuristic in '{spec}'")
    return hs


def get_heuristic(name: str) -> Heuristic:
    key = name.lower().replace("-", "_").replace(" ", "_")
    key = LEGACY_NAMES.get(key, key)
    if key not in HEURISTICS:
        raise KeyError(f"Unknown heuristic '{name}'. Available: {sorted(HEURISTICS)}")
    return HEURISTICS[key]
