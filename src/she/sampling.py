"""Set sampling for SHE (uniform, or local along the training kNN graph), and kNN-graph geodesic distances."""
from __future__ import annotations

import torch

SAMPLING_MODES = ("uniform", "uniform_sparse", "knn_walk", "knn_tree")


@torch.no_grad()
def knn_graph(X: torch.Tensor, k: int, chunk: int = 2048) -> torch.Tensor:
    """Indices of the k nearest other rows of X (Euclidean), shape (n, k). Computed in chunks."""
    n = X.shape[0]
    k = min(k, n - 1)
    out = []
    for s in range(0, n, chunk):
        d = torch.cdist(X[s:s + chunk], X)
        d[torch.arange(d.shape[0], device=X.device), torch.arange(s, s + d.shape[0], device=X.device)] = float("inf")
        out.append(d.topk(k, dim=1, largest=False).indices)
    return torch.cat(out)


def sample_uniform(n_points: int, n_sets: int, N: int, gen: torch.Generator, device) -> torch.Tensor:
    """(n_sets, N) indices: N distinct points per set, uniformly at random."""
    keys = torch.rand((n_sets, n_points), device=device, generator=gen)
    return keys.topk(N, dim=1).indices


def sample_uniform_sparse(n_points: int, n_sets: int, N: int, gen: torch.Generator, device) -> torch.Tensor:
    """Partial Fisher-Yates without allocating the population. O(n_sets * N**2) work."""
    if not 0 < N <= n_points:
        raise ValueError("N must be between 1 and n_points")
    idx = torch.empty((n_sets, N), dtype=torch.long, device=device)
    # Draw swap partners for positions i, then undo earlier swaps on later draws.
    # Later positions cannot equal i, so only the partner -> i substitution is needed.
    for i in reversed(range(N)):
        partner = torch.randint(i, n_points, (n_sets, 1), device=device, generator=gen)
        idx[:, i:i + 1] = partner
        tail = idx[:, i + 1:]
        tail.masked_fill_(tail == partner, i)
    return idx


def sample_local(nbrs: torch.Tensor, n_sets: int, N: int, mode: str, gen: torch.Generator,
                 tries: int = 8) -> torch.Tensor:
    """
    (n_sets, N) indices of distinct points grown along the kNN graph `nbrs` (n, k).
    knn_walk: each new point is a random neighbor of the previously added point.
    knn_tree: each new point is a random neighbor of a random point already in the set.
    A candidate already in the set is redrawn up to `tries` times; after that, a uniformly random
    point not in the set is used (and a walk continues from there).
    """
    n, k = nbrs.shape
    dev = nbrs.device
    rows = torch.arange(n_sets, device=dev)
    idx = torch.empty((n_sets, N), dtype=torch.long, device=dev)
    idx[:, 0] = torch.randint(0, n, (n_sets,), device=dev, generator=gen)
    for step in range(1, N):
        cand = torch.full((n_sets,), -1, dtype=torch.long, device=dev)
        for _ in range(tries):
            open_ = cand < 0
            if not open_.any():
                break
            if mode == "knn_walk":
                src = idx[:, step - 1]
            else:
                src = idx[rows, torch.randint(0, step, (n_sets,), device=dev, generator=gen)]
            c = nbrs[src, torch.randint(0, k, (n_sets,), device=dev, generator=gen)]
            fresh = ~(idx[:, :step] == c[:, None]).any(dim=1)
            cand = torch.where(open_ & fresh, c, cand)
        stuck = cand < 0
        if stuck.any():
            m = int(stuck.sum())
            keys = torch.rand((m, n), device=dev, generator=gen)
            keys.scatter_(1, idx[stuck, :step], -1.0)          # never pick a point already in the set
            cand[stuck] = keys.argmax(dim=1)
        idx[:, step] = cand
    return idx


MAX_GEODESIC_POINTS = 20000      # the dense n x n geodesic matrix is 1.6 GB (float32) at this size


GRAPHS = ("knn", "mutual", "epsilon")


def _sparse(n, rows, cols, vals):
    import numpy as np
    from scipy.sparse import csr_matrix
    return csr_matrix((np.asarray(vals, dtype=np.float64), (np.asarray(rows), np.asarray(cols))), shape=(n, n))


@torch.no_grad()
def _spanning_tree(X: torch.Tensor):
    """Euclidean minimum spanning tree of all rows (dense up to 8000 points, else of the 30-NN graph)."""
    import numpy as np
    from scipy.sparse.csgraph import minimum_spanning_tree
    n = X.shape[0]
    if n <= 8000:
        D = torch.cdist(X, X).cpu().double().numpy()
        D[D == 0] = 1e-12                      # scipy reads zeros as missing edges
        np.fill_diagonal(D, 0)
        T = minimum_spanning_tree(D)
    else:
        nb = knn_graph(X, 30)
        d = torch.linalg.norm(X[nb] - X[:, None, :], dim=-1).clamp_min(1e-12)
        A = _sparse(n, np.repeat(np.arange(n), nb.shape[1]), nb.reshape(-1).cpu().numpy(), d.reshape(-1).cpu().numpy())
        T = minimum_spanning_tree(A.maximum(A.T))
    return T.maximum(T.T)


@torch.no_grad()
def geodesic_distances(X: torch.Tensor, k: int, graph: str = "knn"):
    """
    Shortest-path distances on a neighborhood graph of the rows of X (edge weights: Euclidean
    distances), as an (n, n) float32 tensor on X's device, plus a small info dict.

    graph:
      "knn"     : i ~ j if either is among the other's k nearest neighbors. Pairs in different
                  connected components get twice the largest finite geodesic distance.
      "mutual"  : i ~ j only if each is among the other's k nearest neighbors (fewer shortcut edges
                  across gaps), plus the Euclidean minimum spanning tree so the graph is connected.
      "epsilon" : i ~ j if their distance is below eps, the median distance to the k-th neighbor (one
                  global radius, as in Isomap's theory), plus the minimum spanning tree.
    """
    import numpy as np
    from scipy.sparse.csgraph import connected_components, shortest_path

    if graph not in GRAPHS:
        raise ValueError(f"graph must be one of {GRAPHS}")
    n = X.shape[0]
    if n > MAX_GEODESIC_POINTS:
        raise ValueError(f"geodesic heuristics need an n x n matrix; n = {n} > {MAX_GEODESIC_POINTS}")
    nbrs = knn_graph(X, k)
    k = nbrs.shape[1]
    d = torch.linalg.norm(X[nbrs] - X[:, None, :], dim=-1).clamp_min(1e-12)
    rows = np.repeat(np.arange(n), k)
    cols = nbrs.reshape(-1).cpu().numpy()
    A = _sparse(n, rows, cols, d.reshape(-1).cpu().numpy())
    info = dict(graph=graph, k=k)
    if graph == "knn":
        A = A.maximum(A.T)
    elif graph == "mutual":
        A = A.minimum(A.T)                     # an entry survives only if both directions exist
        A.eliminate_zeros()
        info["mutual_components"] = int(connected_components(A, directed=False)[0])
        A = A.maximum(_spanning_tree(X))
    else:
        eps = float(d[:, -1].median())
        D_rows, D_cols, D_vals = [], [], []
        for s0 in range(0, n, 2048):
            Dc = torch.cdist(X[s0:s0 + 2048], X)
            r, c = torch.nonzero(Dc < eps, as_tuple=True)
            keep = (r + s0) != c
            D_rows.append((r[keep] + s0).cpu().numpy()); D_cols.append(c[keep].cpu().numpy())
            D_vals.append(Dc[r[keep], c[keep]].clamp_min(1e-12).cpu().numpy())
        A = _sparse(n, np.concatenate(D_rows), np.concatenate(D_cols), np.concatenate(D_vals))
        info.update(eps=eps, eps_components=int(connected_components(A, directed=False)[0]))
        A = A.maximum(_spanning_tree(X))
    info["edges"] = int(A.nnz // 2)
    n_comp = int(connected_components(A, directed=False)[0])
    G = shortest_path(A, method="D", directed=False)
    finite = np.isfinite(G)
    fill = 2.0 * G[finite].max() if n_comp > 1 else None
    if fill is not None:
        G[~finite] = fill
    info.update(components=n_comp, disconnected_fill=fill)
    return torch.as_tensor(G, dtype=torch.float32, device=X.device), info
