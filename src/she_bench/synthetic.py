"""
Synthetic manifolds with known intrinsic coordinates (ported from the topology-empirical project).

Dataset names have the form  syn_<manifold>_n<N>_eta<noise>_pad<P>  or  ..._rot<D>:
- manifold: swiss_roll, swiss_roll_hole, s_curve, sphere, flat_torus, rings, hyper_d4_D12 (any d < D);
- noise: isotropic Gaussian with sigma = eta * diameter (total over the manifold's own coordinates);
- pad<P>: append P pure-noise dimensions (sigma = 2% of the diameter). After per-feature
  standardization these weigh as much as the signal coordinates, so with many of them the manifold
  is effectively lost for every method (a stress test, not a fair high-D benchmark);
- rot<D>: embed the manifold isometrically into D dimensions with a random rotation (distances are
  unchanged and the signal is spread over all D features), then add noise with the same total size
  as in the manifold's own dimension (per-feature sigma = eta * diameter * sqrt(D0 / D)).
The manifold sample is fixed (seed 0); split seeds vary as for real data. Labels for stratification
and classification are quartiles of the first intrinsic coordinate (ring id for the linked rings).

Ground-truth measures (`synthetic_metrics`) compare embeddings of the held-out points with the
intrinsic coordinates: latent recovery (kNN-regression R^2), trustworthiness/continuity against the
clean manifold, and the Spearman correlation with true geodesic distances where they are exact.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np

NAME = re.compile(r"^syn_(?P<m>[A-Za-z_0-9]+?)_n(?P<n>\d+)_eta(?P<eta>[\d.]+)_(?P<mode>pad|rot)(?P<k>\d+)$")


def is_synthetic(name: str) -> bool:
    return name.startswith("syn_")


# ---------------------------------------------------------------------------------------------
# Manifolds: sample(n, rng) -> Z, embed(Z) -> X_clean, features(Z) -> regression targets,
# geodesic(Z) -> pairwise geodesic matrix or None
# ---------------------------------------------------------------------------------------------

class SwissRoll:
    """sklearn's swiss roll as a map of [0,1]^2 (t = 1.5 pi (1 + 2 u0), height 21 u1), optionally with a hole."""

    def __init__(self, hole=False):
        self.hole = hole

    def sample(self, n, rng):
        Z = np.empty((0, 2))
        while len(Z) < n:
            c = rng.uniform(0, 1, size=(2 * n, 2))
            if self.hole:
                c = c[((c[:, 0] - 1 / 3) / (1 / 6)) ** 2 + ((c[:, 1] - 0.5) / (4 / 21)) ** 2 >= 1]
            Z = np.vstack([Z, c])
        return Z[:n]

    def embed(self, Z):
        t = 1.5 * np.pi * (1 + 2 * Z[:, 0])
        return np.column_stack([t * np.cos(t), 21 * Z[:, 1], t * np.sin(t)])

    features = staticmethod(lambda Z: Z)

    def geodesic(self, Z):
        if self.hole:
            return None      # non-convex domain: no closed form
        # Developable surface: geodesic = hypot(arc-length difference along the spiral, height difference)
        t = 1.5 * np.pi * (1 + 2 * Z[:, 0])
        s = 0.5 * (t * np.sqrt(1 + t ** 2) + np.arcsinh(t))       # arc length of r = t
        return np.hypot(s[:, None] - s[None], 21 * (Z[:, 1][:, None] - Z[:, 1][None]))


class SCurve:
    def sample(self, n, rng):
        return rng.uniform(0, 1, size=(n, 2))

    def embed(self, Z):
        t = 3 * np.pi * (Z[:, 0] - 0.5)
        return np.column_stack([np.sin(t), 2 * Z[:, 1], np.sign(t) * (np.cos(t) - 1)])

    features = staticmethod(lambda Z: Z)

    def geodesic(self, Z):
        return np.hypot(3 * np.pi * (Z[:, 0][:, None] - Z[:, 0][None]), 2 * (Z[:, 1][:, None] - Z[:, 1][None]))


class Sphere:
    def sample(self, n, rng):
        v = rng.normal(size=(n, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def embed(self, Z):
        return Z.copy()

    features = staticmethod(lambda Z: Z)

    def geodesic(self, Z):
        return np.arccos(np.clip(Z @ Z.T, -1, 1))


class FlatTorus:
    """Flat torus in R^4 (two unit circles); geodesics are exact (wrapped angle differences)."""

    def sample(self, n, rng):
        return rng.uniform(0, 2 * np.pi, size=(n, 2))

    def embed(self, Z):
        return np.column_stack([np.cos(Z[:, 0]), np.sin(Z[:, 0]), np.cos(Z[:, 1]), np.sin(Z[:, 1])])

    features = staticmethod(lambda Z: np.column_stack([np.cos(Z), np.sin(Z)]))

    def geodesic(self, Z):
        d = np.abs(Z[:, None] - Z[None]) % (2 * np.pi)
        d = np.minimum(d, 2 * np.pi - d)
        return np.hypot(d[..., 0], d[..., 1])


class Rings:
    """Two linked unit circles; geodesics within a ring are arc lengths, between rings infinite (excluded)."""

    def sample(self, n, rng):
        return np.column_stack([np.arange(n) % 2, rng.uniform(0, 2 * np.pi, size=n)]).astype(float)

    def embed(self, Z):
        ring, a = Z[:, 0].astype(int), Z[:, 1]
        X = np.column_stack([np.cos(a), np.sin(a), np.zeros(len(a))])
        r1 = ring == 1
        X[r1] = np.column_stack([1 + np.cos(a[r1]), np.zeros(r1.sum()), np.sin(a[r1])])
        return X

    features = staticmethod(lambda Z: np.column_stack([Z[:, 0], np.cos(Z[:, 1]), np.sin(Z[:, 1])]))

    def geodesic(self, Z):
        d = np.abs(Z[:, 1][:, None] - Z[:, 1][None]) % (2 * np.pi)
        g = np.minimum(d, 2 * np.pi - d)
        g[Z[:, 0][:, None] != Z[:, 0][None]] = np.inf
        return g


class HyperManifold:
    """Random smooth immersion of [1.5, 4.5]^d into R^D: paired Archimedean spirals, pass-through
    coordinates and harmonic waves, then a random rotation (topology-empirical's HyperManifoldImmersion)."""

    def __init__(self, d, D, seed=0):
        if D <= d:
            raise ValueError("hyper-manifold needs D > d")
        self.d, self.D = d, D
        rng = np.random.RandomState(seed)
        n_pairs = min(d, D // 2)
        self.omega = rng.uniform(1.2, 2.4, size=n_pairs)
        self.theta = rng.uniform(0, 2 * np.pi, size=n_pairs)
        n_pass = min(d - n_pairs, D - 2 * n_pairs)
        n_waves = D - 2 * n_pairs - n_pass
        self.freqs = rng.uniform(0.8, 2.0, size=(n_waves, d))
        self.phases = rng.uniform(0, 2 * np.pi, size=(n_waves, d))
        self.weights = rng.normal(0, 1.0, size=(n_waves, d))
        self.Q, _ = np.linalg.qr(rng.randn(D, D))

    def sample(self, n, rng):
        return rng.uniform(1.5, 4.5, size=(n, self.d))

    def embed(self, Z):
        u = np.zeros((len(Z), self.D))
        n_pairs = len(self.omega)
        for j in range(n_pairs):
            ang = self.omega[j] * Z[:, j] + self.theta[j]
            u[:, 2 * j], u[:, 2 * j + 1] = Z[:, j] * np.cos(ang), Z[:, j] * np.sin(ang)
        col = 2 * n_pairs
        for j in range(n_pairs, self.d):
            if col < self.D:
                u[:, col] = Z[:, j]
                col += 1
        for m in range(len(self.freqs)):
            u[:, col + m] = (self.weights[m] * np.sin(self.freqs[m] * Z + self.phases[m])).sum(axis=1)
        return u @ self.Q.T

    features = staticmethod(lambda Z: Z)

    def geodesic(self, Z):
        return None


def get_manifold(name: str):
    if name == "swiss_roll":
        return SwissRoll()
    if name == "swiss_roll_hole":
        return SwissRoll(hole=True)
    if name == "s_curve":
        return SCurve()
    if name == "sphere":
        return Sphere()
    if name == "flat_torus":
        return FlatTorus()
    if name == "rings":
        return Rings()
    m = re.fullmatch(r"hyper_d(\d+)_D(\d+)", name)
    if m:
        return HyperManifold(int(m.group(1)), int(m.group(2)))
    raise KeyError(f"unknown synthetic manifold '{name}'")


@lru_cache(maxsize=16)
def generate(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(X observed, y labels, Z intrinsic coordinates, X_clean) for a synthetic dataset name."""
    m = NAME.match(name)
    if not m:
        raise ValueError(f"bad synthetic dataset name '{name}' (expected syn_<manifold>_n<N>_eta<x>_pad<P> or _rot<D>)")
    man = get_manifold(m.group("m"))
    n, eta, mode, k = int(m.group("n")), float(m.group("eta")), m.group("mode"), int(m.group("k"))
    rng = np.random.RandomState(0)
    Z = man.sample(n, rng)
    X_clean = man.embed(Z)
    D0 = X_clean.shape[1]
    diam = np.linalg.norm(X_clean.max(0) - X_clean.min(0))
    noise = lambda shape, sigma: np.random.RandomState(2).normal(0, sigma, size=shape)
    if mode == "rot" and k > 0:
        if k < D0:
            raise ValueError(f"{name}: rot{k} is smaller than the manifold's dimension {D0}")
        Q, _ = np.linalg.qr(np.random.RandomState(1).randn(k, D0))       # k x D0, orthonormal columns
        X = X_clean @ Q.T
        if eta > 0:
            X = X + noise(X.shape, eta * diam * np.sqrt(D0 / k))
    else:
        X = X_clean
        if k:
            X = np.hstack([X, np.random.RandomState(1).normal(0, 0.02 * diam, size=(n, k))])
        if eta > 0:
            X = X + noise(X.shape, eta * diam)
    if isinstance(man, Rings):
        y = Z[:, 0].astype(np.int64)
    else:
        y = np.digitize(Z[:, 0], np.quantile(Z[:, 0], [0.25, 0.5, 0.75])).astype(np.int64)
    return X.astype(np.float32), y, Z, X_clean


def synthetic_metrics(name: str, train_idx, test_idx, Z_train_emb, Z_test_emb, k: int = 10,
                      max_points: int = 1000) -> dict:
    """Ground-truth measures on the held-out points (at most `max_points`, fixed subsample)."""
    from scipy.stats import spearmanr
    from sklearn.manifold import trustworthiness
    from sklearn.metrics import r2_score
    from sklearn.neighbors import KNeighborsRegressor

    _, _, Z, X_clean = generate(name)
    man = get_manifold(NAME.match(name).group("m"))
    F = man.features(Z)
    reg = KNeighborsRegressor(n_neighbors=k, weights="distance").fit(Z_train_emb, F[train_idx])
    out = dict(latent_r2=float(r2_score(F[test_idx], reg.predict(Z_test_emb))))
    sel = np.arange(len(test_idx))
    if len(sel) > max_points:
        sel = np.random.default_rng(0).choice(len(sel), max_points, replace=False)
    ti, E = np.asarray(test_idx)[sel], Z_test_emb[sel]
    out[f"manifold_trustworthiness@{k}"] = float(trustworthiness(X_clean[ti], E, n_neighbors=k))
    out[f"manifold_continuity@{k}"] = float(trustworthiness(E, X_clean[ti], n_neighbors=k))
    G = man.geodesic(Z[ti])
    if G is not None:
        iu = np.triu_indices(len(ti), 1)
        g = G[iu]
        e = np.linalg.norm(E[:, None] - E[None], axis=-1)[iu]
        ok = np.isfinite(g)
        out["geodesic_spearman"] = float(spearmanr(g[ok], e[ok]).statistic)
    return out
