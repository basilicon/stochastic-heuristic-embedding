"""
Embedding methods behind one interface: `make_method(name, latent_dim, seed, device, **params)`
returns an object with `fit(X_train)` and `transform(X) -> (n, latent_dim)`. Every method is fit on
the standardized training part only and then applied unchanged to the test part.

Official implementations are used where they exist (PHATE: `phate`; UMAP and parametric UMAP:
`umap-learn`; t-SNE: `openTSNE`; TriMap: `trimap`; TopoAE: the authors' code, vendored in
`_vendor/topoae`). SHE, the autoencoder, SCARF (no official release) and HP-MDS / P-MDS are
implemented here with the same MLP encoder (`she.encoders.mlp_encoder`).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from she import SHE
from she.encoders import hidden_width, mlp_encoder
from she.model import resolve_device
from she.sampling import geodesic_distances


class InvalidForData(ValueError):
    """The method or setting cannot run on this data (e.g. more components than samples)."""


# ---------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------

METHODS: Dict[str, Callable] = {}
# Methods whose output does not depend on latent_dim (evaluated once per split).
DIM_FREE = {"raw"}
# Methods that need a GPU-capable torch install to be practical.
NEURAL = {"she", "untrained", "autoencoder", "vae", "topoae", "scarf", "hpmds", "pmds", "ptsne", "she_kl"}


def register(name: str):
    def deco(fn):
        METHODS[name] = fn
        return fn
    return deco


def make_method(name: str, latent_dim: int, seed: int, device: Optional[str] = None, **params):
    if name not in METHODS:
        raise KeyError(f"Unknown method '{name}'. Available: {sorted(METHODS)}")
    return METHODS[name](latent_dim=latent_dim, seed=seed, device=device, **params)


def max_latent_dim(name: str, n_train: int, n_features: int) -> int:
    """Largest meaningful latent size for a method on this data."""
    if name in ("pca",):
        return min(n_train, n_features)
    if name == "tsne":
        return 2      # openTSNE's FFT gradients support 1-2 dimensions; Barnes-Hut beyond 3 is impractical
    return n_features


def _np32(X) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(X, dtype=np.float32))


class _Wrapper:
    """Base for simple wrappers: subclasses set self.model in fit and implement _transform."""

    def __init__(self, latent_dim: int, seed: int, device: Optional[str] = None, **params):
        self.latent_dim, self.seed, self.device, self.params = latent_dim, seed, device, params

    def fit(self, X):
        raise NotImplementedError

    def transform(self, X) -> np.ndarray:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# Controls and classic baselines
# ---------------------------------------------------------------------------------------------

@register("raw")
class Raw(_Wrapper):
    """The standardized input features themselves (no reduction)."""

    def fit(self, X):
        return self

    def transform(self, X):
        return _np32(X)


@register("pca")
class PCA(_Wrapper):
    def fit(self, X):
        from sklearn.decomposition import PCA as _PCA
        if self.latent_dim > min(X.shape):
            raise InvalidForData(f"PCA: {self.latent_dim} components > min{X.shape}")
        self.model = _PCA(n_components=self.latent_dim, random_state=self.seed).fit(X)
        return self

    def transform(self, X):
        return _np32(self.model.transform(X))


@register("random_projection")
class RandomProjection(_Wrapper):
    """Gaussian random projection (Johnson-Lindenstrauss), entries N(0, 1/U)."""

    def fit(self, X):
        from sklearn.random_projection import GaussianRandomProjection
        self.model = GaussianRandomProjection(n_components=self.latent_dim, random_state=self.seed).fit(X)
        return self

    def transform(self, X):
        return _np32(self.model.transform(X))


@register("isomap")
class Isomap(_Wrapper):
    """sklearn Isomap (geodesic MDS on the kNN graph); new points are embedded through their training neighbors.
    params: n_neighbors (default 10, the same graph size as SHE's geodesic heuristics)."""

    def fit(self, X):
        from sklearn.manifold import Isomap as _Isomap
        if self.latent_dim >= X.shape[0]:
            raise InvalidForData(f"Isomap: {self.latent_dim} components >= {X.shape[0]} samples")
        try:
            self.model = _Isomap(n_neighbors=self.params.get("n_neighbors", 10), n_components=self.latent_dim,
                                 n_jobs=1).fit(X)
        except ValueError as e:
            # Geodesic distances are not exactly Euclidean: with few samples, fewer than latent_dim
            # eigenvalues are clearly positive, and sklearn refuses to return the rest
            if "negative eigenvalues" in str(e):
                raise InvalidForData(f"Isomap: fewer than {self.latent_dim} positive eigenvalues ({e})") from e
            raise
        return self

    def transform(self, X):
        return _np32(self.model.transform(X))


# ---------------------------------------------------------------------------------------------
# SHE and the untrained-encoder control
# ---------------------------------------------------------------------------------------------

@register("she")
class SHEMethod(_Wrapper):
    """params: heuristic, set_size, sets_per_batch, and optionally hidden_dim, num_layers, epochs, lr, subsampling."""

    def fit(self, X):
        self.model = SHE(latent_dim=self.latent_dim, seed=self.seed, device=self.device, **self.params).fit(X)
        return self

    def transform(self, X):
        return self.model.transform(X)

    def diagnostics(self) -> dict:
        return dict(schedule=self.model.schedule_, history=self.model.history_)


@register("untrained")
class Untrained(_Wrapper):
    """The SHE encoder at its random initialization (same architecture and seed, no training)."""

    def fit(self, X):
        p = dict(self.params)
        self.model = SHE(heuristic="pairwise", set_size=2, epochs=0, latent_dim=self.latent_dim, seed=self.seed,
                         device=self.device, hidden_dim=p.get("hidden_dim", 128),
                         num_layers=p.get("num_layers", 1)).fit(X)
        return self

    def transform(self, X):
        return self.model.transform(X)


# ---------------------------------------------------------------------------------------------
# Official non-neural packages
# ---------------------------------------------------------------------------------------------

@register("phate")
class PHATE(_Wrapper):
    """phate.PHATE; new points are embedded with PHATE.transform (Nystrom-style extension of the diffusion operator)."""

    def fit(self, X):
        import phate
        p = dict(knn=5, decay=40, t="auto", n_jobs=1)
        p.update(self.params)
        p["knn"] = min(p["knn"], len(X) - 2)
        self.model = phate.PHATE(n_components=self.latent_dim, random_state=self.seed, verbose=0, **p).fit(X)
        return self

    def transform(self, X):
        return _np32(self.model.transform(X))


@register("umap")
class UMAP(_Wrapper):
    """umap.UMAP; new points are embedded with UMAP.transform."""

    def fit(self, X):
        import umap
        p = dict(n_neighbors=15, min_dist=0.1)
        p.update(self.params)
        p["n_neighbors"] = min(p["n_neighbors"], len(X) - 1)
        if self.latent_dim >= len(X) - 1:
            raise InvalidForData("UMAP: spectral initialization needs latent_dim < n_train - 1")
        self.model = umap.UMAP(n_components=self.latent_dim, random_state=self.seed, **p).fit(X)
        return self

    def transform(self, X):
        return _np32(self.model.transform(X))


@register("parametric_umap")
class ParametricUMAP(_Wrapper):
    """
    umap.parametric_umap.ParametricUMAP (requires TensorFlow; a GPU is recommended).

    Keras 3 compiles the training step with XLA on a GPU by default (jit_compile="auto"), and on our cluster's
    GPU nodes the XLA-compiled step returned NaN embeddings. umap-learn calls compile() inside UMAPModel
    without a way to pass jit_compile, so it is forced off here; the GPU then trains normally.
    TensorFlow from pip still compiles some kernels (e.g. Adam's Pow) at run time and needs CUDA's libdevice:
    set XLA_FLAGS=--xla_gpu_cuda_data_dir=$CUDA_HOME if TensorFlow cannot find it.
    Parameter `tf_device`: "gpu" (default; uses a GPU if one is visible) or "cpu".
    """

    def fit(self, X):
        import tensorflow as tf
        from umap import parametric_umap as pu
        p = dict(n_neighbors=15, min_dist=0.1, tf_device="gpu")
        p.update(self.params)
        if p.pop("tf_device") == "cpu":
            try:
                tf.config.set_visible_devices([], "GPU")
            except RuntimeError:    # TensorFlow already initialized in this process (same setting)
                pass
        if not getattr(pu.UMAPModel.compile, "_she_no_xla", False):
            original = pu.UMAPModel.compile

            def compile_without_xla(model, *args, **kwargs):
                kwargs["jit_compile"] = False
                return original(model, *args, **kwargs)
            compile_without_xla._she_no_xla = True
            pu.UMAPModel.compile = compile_without_xla
        _PU = pu.ParametricUMAP
        tf.random.set_seed(self.seed)
        p["n_neighbors"] = min(p["n_neighbors"], len(X) - 1)
        self.model = _PU(n_components=self.latent_dim, random_state=self.seed, verbose=False, **p).fit(_np32(X))
        return self

    def transform(self, X):
        return _np32(self.model.transform(_np32(X)))


@register("tsne")
class TSNE(_Wrapper):
    """openTSNE; new points are embedded with TSNEEmbedding.transform (optimized against the fixed training embedding)."""

    def fit(self, X):
        from openTSNE import TSNE as _TSNE
        if self.latent_dim > 2:
            raise InvalidForData("t-SNE is run for latent_dim <= 2 only")
        p = dict(perplexity=30)
        p.update(self.params)
        p["perplexity"] = min(p["perplexity"], (len(X) - 1) / 3)
        self.model = _TSNE(n_components=self.latent_dim, random_state=self.seed, n_jobs=1, verbose=False, **p).fit(_np32(X))
        return self

    def transform(self, X):
        return _np32(self.model.transform(_np32(X)))


def knn_interpolate(X_train, Z_train, X, k: int = 5) -> np.ndarray:
    """Out-of-sample embedding: inverse-distance-weighted mean of the k nearest training points' embeddings."""
    from sklearn.neighbors import NearestNeighbors
    nn_ = NearestNeighbors(n_neighbors=min(k, len(X_train))).fit(X_train)
    dist, idx = nn_.kneighbors(X)
    w = 1.0 / np.maximum(dist, 1e-12)
    w /= w.sum(axis=1, keepdims=True)
    return _np32((Z_train[idx] * w[..., None]).sum(axis=1))


@register("trimap")
class TriMap(_Wrapper):
    """trimap.TRIMAP fit on the training part; trimap has no transform, so new points use `knn_interpolate`."""

    def fit(self, X):
        import trimap
        p = dict(n_inliers=12, n_outliers=4, n_random=3, interp_k=5)
        p.update(self.params)
        self.interp_k = p.pop("interp_k")
        p["n_inliers"] = min(p["n_inliers"], len(X) - 2)
        np.random.seed(self.seed)
        self.X_train = _np32(X)
        self.Z_train = _np32(trimap.TRIMAP(n_dims=self.latent_dim, verbose=False, **p).fit_transform(self.X_train))
        return self

    def transform(self, X):
        X = _np32(X)
        if X.shape == self.X_train.shape and np.array_equal(X, self.X_train):
            return self.Z_train
        return knn_interpolate(self.X_train, self.Z_train, X, self.interp_k)


# ---------------------------------------------------------------------------------------------
# Neural baselines (shared encoder)
# ---------------------------------------------------------------------------------------------

def mlp_decoder(input_dim: int, latent_dim: int, hidden_dim: int = 128, num_layers: int = 1) -> nn.Sequential:
    width = hidden_width(input_dim, latent_dim, hidden_dim)
    layers, prev = [], latent_dim
    for _ in range(num_layers):
        layers += [nn.Linear(prev, width), nn.LayerNorm(width), nn.ReLU()]
        prev = width
    layers.append(nn.Linear(prev, input_dim))
    return nn.Sequential(*layers)


class _Torch(_Wrapper):
    """
    Mini-batch training loop shared by the neural baselines (Adam, shuffled batches each epoch).
    lr_schedule: "constant" or "cosine" (annealed to 0 over all optimizer steps), as for SHE.
    """
    defaults = dict(epochs=800, batch_size=64, lr=1e-3, hidden_dim=128, num_layers=1, lr_schedule="constant")

    def __init__(self, latent_dim, seed, device=None, **params):
        p = dict(self.defaults)
        p.update(params)
        super().__init__(latent_dim, seed, device, **p)

    def build(self, input_dim: int) -> nn.Module:
        raise NotImplementedError

    def loss(self, xb: torch.Tensor, X_all: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def fit(self, X):
        dev = resolve_device(self.device)
        X = torch.as_tensor(_np32(X), device=dev)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.module = self.build(X.shape[1]).to(dev)
        opt = torch.optim.Adam(self.module.parameters(), lr=self.params["lr"])
        gen = torch.Generator(device=dev)
        gen.manual_seed(self.seed)
        bs = min(self.params["batch_size"], len(X))
        steps_per_epoch = sum(1 for s in range(0, len(X), bs) if min(bs, len(X) - s) >= 4)
        total_steps = max(1, self.params["epochs"] * steps_per_epoch)
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
                 if self.params["lr_schedule"] == "cosine" else None)
        self.history_ = []
        self.module.train()
        for epoch in range(self.params["epochs"]):
            perm = torch.randperm(len(X), device=dev, generator=gen)
            total, n = 0.0, 0
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]
                if len(idx) < 4:          # too few points for pairwise / contrastive losses
                    continue
                self._batch_idx = idx     # for losses that need precomputed per-point quantities
                loss = self.loss(X[idx], X)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()
                total, n = total + loss.item(), n + 1
            if n:
                self.history_.append(dict(epoch=epoch, loss=total / n))
        self.module.eval()
        return self

    @torch.no_grad()
    def transform(self, X):
        dev = next(self.module.parameters()).device
        X = _np32(X)
        out = [self.encode(torch.as_tensor(X[i:i + 8192], device=dev)).cpu().numpy() for i in range(0, len(X), 8192)]
        return _np32(np.concatenate(out))

    def diagnostics(self) -> dict:
        return dict(history=self.history_[:: max(1, len(self.history_) // 50)])


class MLPAutoencoder(nn.Module):
    """MLP autoencoder with upstream TopoAE's AutoencoderModel interface (encode, decode, forward -> (loss, parts))."""

    def __init__(self, input_dim, latent_dim, hidden_dim, num_layers):
        super().__init__()
        self.enc = mlp_encoder(input_dim, latent_dim, hidden_dim, num_layers)
        self.dec = mlp_decoder(input_dim, latent_dim, hidden_dim, num_layers)

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        rec = torch.mean((self.dec(self.enc(x)) - x) ** 2)
        return rec, {"loss.reconstruction": rec}


@register("autoencoder")
class Autoencoder(_Torch):
    """Plain MLP autoencoder (mean squared reconstruction error)."""

    def build(self, input_dim):
        p = self.params
        self.ae = MLPAutoencoder(input_dim, self.latent_dim, p["hidden_dim"], p["num_layers"])
        self.encoder = self.ae.enc
        return self.ae

    def loss(self, xb, X_all):
        return self.ae(xb)[0]


class _VAEModule(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim, num_layers):
        super().__init__()
        width = hidden_width(input_dim, latent_dim, hidden_dim)
        layers, prev = [], input_dim
        for _ in range(num_layers):
            layers += [nn.Linear(prev, width), nn.LayerNorm(width), nn.ReLU()]
            prev = width
        self.trunk = nn.Sequential(*layers)
        self.mu, self.logvar = nn.Linear(width, latent_dim), nn.Linear(width, latent_dim)
        self.dec = mlp_decoder(input_dim, latent_dim, hidden_dim, num_layers)


@register("vae")
class VAE(_Torch):
    """
    Variational autoencoder (Kingma & Welling 2014) with the shared encoder trunk, Gaussian encoder
    (mean and log-variance heads), unit-variance Gaussian likelihood and weight `beta` on the KL term.
    The embedding is the posterior mean.
    """
    defaults = dict(_Torch.defaults, beta=1.0)

    def build(self, input_dim):
        p = self.params
        self.net = _VAEModule(input_dim, self.latent_dim, p["hidden_dim"], p["num_layers"])
        return self.net

    def encode(self, x):
        return self.net.mu(self.net.trunk(x))

    def loss(self, xb, X_all):
        h = self.net.trunk(xb)
        mu, logvar = self.net.mu(h), self.net.logvar(h).clamp(-20, 20)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        rec = 0.5 * ((self.net.dec(z) - xb) ** 2).sum(dim=1).mean()
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1).mean()
        return rec + self.params["beta"] * kl


def tsne_joint_probabilities(D2: torch.Tensor, perplexity: float, iters: int = 64) -> torch.Tensor:
    """Symmetric t-SNE input affinities P for one batch: per-point Gaussian bandwidths by binary search on perplexity."""
    n = D2.shape[0]
    D2 = D2 / D2[D2 > 0].mean().clamp_min(1e-12)            # scale-free start for the search
    eye = torch.eye(n, dtype=torch.bool, device=D2.device)
    target = math.log(perplexity)
    beta = torch.ones(n, device=D2.device, dtype=D2.dtype)
    lo = torch.zeros_like(beta)
    hi = torch.full_like(beta, float("inf"))
    for _ in range(iters):
        P = torch.exp(-D2 * beta[:, None]).masked_fill(eye, 0.0)
        s = P.sum(dim=1).clamp_min(1e-30)
        H = torch.log(s) + beta * (D2 * P).sum(dim=1) / s      # entropy (nats) of each row
        too_flat = H > target                                  # entropy too high -> narrower kernel
        lo = torch.where(too_flat, beta, lo)
        hi = torch.where(too_flat, hi, beta)
        beta = torch.where(torch.isinf(hi), beta * 2, (lo + hi) / 2)
    P = P / s[:, None]
    return ((P + P.T) / (2 * n)).clamp_min(1e-12)


@register("ptsne")
class ParametricTSNE(_Torch):
    """
    Parametric t-SNE (van der Maaten, AISTATS 2009) on the shared encoder: per mini-batch, input
    affinities P with the given perplexity, Student-t similarities Q in the latent space with
    `dof` degrees of freedom (default U - 1, as recommended there for U > 2; 1 for U <= 2), and
    loss KL(P || Q). No official implementation is maintained, so this follows the paper.
    """
    defaults = dict(_Torch.defaults, batch_size=512, perplexity=30.0, dof=None)

    def build(self, input_dim):
        p = self.params
        self.encoder = mlp_encoder(input_dim, self.latent_dim, p["hidden_dim"], p["num_layers"])
        return self.encoder

    def loss(self, xb, X_all):
        n = len(xb)
        perp = min(self.params["perplexity"], (n - 1) / 3)
        with torch.no_grad():
            P = tsne_joint_probabilities(torch.cdist(xb, xb) ** 2, perp)
        a = self.params["dof"] or max(1.0, self.latent_dim - 1.0)
        z = self.encoder(xb)
        num = (1 + torch.cdist(z, z) ** 2 / a) ** (-(a + 1) / 2)
        num = num.masked_fill(torch.eye(n, dtype=torch.bool, device=xb.device), 0.0)
        Q = (num / num.sum()).clamp_min(1e-12)
        return (P * (torch.log(P) - torch.log(Q))).sum()


@register("topoae")
class TopoAE(_Torch):
    """Topological autoencoder (authors' code, vendored) around the same MLP autoencoder. params: lam."""
    defaults = dict(_Torch.defaults, lam=1.0)

    def build(self, input_dim):
        from ._vendor.topoae.approx_based import TopologicallyRegularizedAutoencoder
        p = self.params
        ae = MLPAutoencoder(input_dim, self.latent_dim, p["hidden_dim"], p["num_layers"])
        self.model = TopologicallyRegularizedAutoencoder(lam=p["lam"], autoencoder_model=ae,
                                                         toposig_kwargs={"match_edges": "symmetric"})
        self.encoder = ae.enc
        return self.model

    def loss(self, xb, X_all):
        return self.model(xb)[0]


class _SCARFModule(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim, num_layers, proj_dim):
        super().__init__()
        self.enc = mlp_encoder(input_dim, latent_dim, hidden_dim, num_layers)
        self.head = nn.Sequential(nn.Linear(latent_dim, proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim))


@register("scarf")
class SCARF(_Torch):
    """
    SCARF (Bahri et al., ICLR 2022), implemented from the paper: each feature of an anchor is replaced,
    with probability `corruption_rate`, by that feature's value in a random *training* row (its empirical
    marginal); anchor and corrupted view go through encoder and projection head; InfoNCE loss.
    """
    defaults = dict(_Torch.defaults, corruption_rate=0.6, temperature=1.0, proj_dim=64)

    def build(self, input_dim):
        p = self.params
        self.net = _SCARFModule(input_dim, self.latent_dim, p["hidden_dim"], p["num_layers"], p["proj_dim"])
        self.encoder = self.net.enc
        return self.net

    def loss(self, xb, X_all):
        p = self.params
        mask = torch.rand(xb.shape, device=xb.device) < p["corruption_rate"]
        rows = torch.randint(0, len(X_all), xb.shape, device=xb.device)
        marginal = torch.gather(X_all, 0, rows)
        view = torch.where(mask, marginal, xb)
        za = nn.functional.normalize(self.net.head(self.net.enc(xb)), dim=1)
        zb = nn.functional.normalize(self.net.head(self.net.enc(view)), dim=1)
        logits = za @ zb.T / p["temperature"]
        target = torch.arange(len(xb), device=xb.device)
        return nn.functional.cross_entropy(logits, target)


def _poincare_dist(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    un = (u ** 2).sum(-1, keepdim=True).clamp(max=1 - eps)
    vn = (v ** 2).sum(-1, keepdim=True).clamp(max=1 - eps)
    sq = torch.cdist(u, v) ** 2
    arg = 1 + 2 * sq / ((1 - un) @ (1 - vn).T).clamp_min(eps)
    return torch.acosh(arg.clamp_min(1 + eps))


def expmap0(v: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Exponential map at the origin of the Poincare ball (curvature -1), kept inside radius 1 - eps."""
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.tanh(n) * (1 - eps) * v / n


def logmap0(z: torch.Tensor) -> torch.Tensor:
    """Logarithmic map at the origin: ball coordinates -> tangent space (Euclidean)."""
    n = z.norm(dim=-1, keepdim=True).clamp(1e-12, 1 - 1e-7)
    return torch.atanh(n) * z / n


def _normalized_distance_mse(D_in: torch.Tensor, D_lat: torch.Tensor) -> torch.Tensor:
    return torch.mean((D_lat / (D_lat.std() + 1e-8) - D_in / (D_in.std() + 1e-8)) ** 2)


@register("pmds")
class ParametricMDS(_Torch):
    """
    Parametric metric MDS: MLP encoder trained to match std-normalized pairwise distances per mini-batch.
    With geo_graph ("knn", "mutual" or "epsilon") the input distances are shortest paths on that graph of
    the training set (geo_knn neighbors), as for SHE's geodesic heuristics: a parametric Isomap, and the
    distance-matching twin of geodesic SHE.
    """
    defaults = dict(_Torch.defaults, geo_graph=None, geo_knn=10)

    def build(self, input_dim):
        p = self.params
        self.encoder = mlp_encoder(input_dim, self.latent_dim, p["hidden_dim"], p["num_layers"])
        return self.encoder

    def fit(self, X):
        self.G = None
        if self.params["geo_graph"]:
            Xt = torch.as_tensor(_np32(X), device=resolve_device(self.device))
            self.G, self.geodesic_info_ = geodesic_distances(Xt, self.params["geo_knn"], self.params["geo_graph"])
        super().fit(X)
        self.G = None             # not needed for transform; frees memory
        return self

    def loss(self, xb, X_all):
        Z = self.encoder(xb)
        if self.G is not None:
            i = self._batch_idx
            D_in = self.G[i[:, None], i[None, :]]
        else:
            D_in = torch.cdist(xb, xb)
        return _normalized_distance_mse(D_in, torch.cdist(Z, Z))


@register("hpmds")
class HyperbolicParametricMDS(ParametricMDS):
    """
    Hyperbolic parametric MDS (HP-MDS): the encoder output is mapped into the Poincare ball by the
    exponential map at the origin and Poincare distances are matched to input distances. For
    downstream use, embeddings are returned in the tangent space at the origin (log map).
    """

    def loss(self, xb, X_all):
        z = expmap0(self.encoder(xb))
        return _normalized_distance_mse(torch.cdist(xb, xb), _poincare_dist(z, z))

    def encode(self, x):
        return logmap0(expmap0(self.encoder(x)))


# The exploratory anchored-KL method ("she_kl") lives in its own module, which is optional.
try:
    from . import methods_anchored  # noqa: E402,F401  (registers "she_kl")
except ModuleNotFoundError:
    pass
