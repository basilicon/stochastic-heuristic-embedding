"""The Stochastic Heuristic Embedding estimator."""
from __future__ import annotations

import math
import warnings
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from .encoders import mlp_encoder
from .heuristics import Heuristic, parse_heuristics
from .sampling import SAMPLING_MODES, geodesic_distances, knn_graph, sample_local, sample_uniform, sample_uniform_sparse

WEIGHTINGS = ("equal", "uncertainty")


def standardize(V: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Z-score along the last dimension (population std)."""
    mean = V.mean(dim=-1, keepdim=True)
    std = V.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
    return (V - mean) / std


def resolve_device(device: Optional[str]) -> torch.device:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


class SHE:
    """
    Stochastic Heuristic Embedding.

    Each training step draws `sets_per_batch` (B) random sets of `set_size` (N) training points (no
    repeats within a set; sets may share points), evaluates a geometric heuristic on every set in
    the input space and in the encoder's output space, z-scores both value vectors within the
    batch, and minimizes their mean squared difference.

    A "chimera" combines several heuristics on the same sets: each is standardized and matched on
    its own, and the per-heuristic losses are combined with fixed weights or learned uncertainty
    weights.

    Per epoch, ceil(M_train * subsampling / (B * N)) batches are drawn. To use the GPU efficiently,
    up to `points_per_step // (B * N)` of these batches are processed together in one optimizer
    step; each is still standardized on its own, and their losses are averaged.

    Parameters
    ----------
    heuristic : name of a heuristic in `she.heuristics.HEURISTICS` (e.g. "greedy_path", "pairwise"), or a
        chimera: "a+b+c" or a list of names.
    weights : how a chimera's per-heuristic losses L_h are combined.
        "equal" (or None) : the mean of the L_h;
        list of floats    : sum_h w_h L_h / sum_h w_h;
        "uncertainty"     : learned weights (Kendall et al., 2018): sum_h 0.5 exp(-s_h) L_h + 0.5 s_h, with one
                            trainable log-variance s_h per heuristic.
    set_size : N, points per set.
    sets_per_batch : B, sets per standardized batch (B >= 3 recommended; with B = 2 every z-score is +-1).
    latent_dim : U, embedding dimension.
    hidden_dim, num_layers : encoder capacity (see `she.encoders.mlp_encoder`).
    epochs : training epochs (default 800, chosen in the pilot); 0 returns the randomly initialized encoder.
    lr : Adam learning rate.
    subsampling : fraction of the training set covered by sampled sets per epoch.
    points_per_step : target number of points per optimizer step (GPU batching; see above).
    seed : controls initialization and set sampling.
    device : "cuda", "cpu" or None (auto).
    record_every : record loss and gradient norm every this many steps (None: about 50 records).
    sampling : how sets are drawn.
        "uniform"  : N distinct training points uniformly at random (global geometry);
        "knn_walk" : a random walk on the training kNN graph (each new point is a random neighbor of
                     the previous one; local, chain-like sets);
        "knn_tree" : random tree growth on the kNN graph (each new point is a random neighbor of a
                     random point already in the set; local, compact sets).
        "uniform_sparse": same distribution as uniform, with work independent of the dataset size.
        Local modes restart from a uniformly random unused point when a walk is stuck.
    knn : neighbors per point for the local sampling graph (built once, in the input space).
    lr_schedule : "constant" or "cosine" (cosine annealing of the learning rate to 0 over training).
    geo_knn : neighbors per point for the graph whose shortest paths give the geodesic heuristics' input
        distances (computed once on the training set; test points are embedded by the encoder alone).
    geo_graph : that graph's type: "knn", "mutual" (mutual kNN + minimum spanning tree) or "epsilon"
        (radius = median k-th neighbor distance, + minimum spanning tree); see `she.sampling.geodesic_distances`.
    """

    def __init__(
        self,
        heuristic: str = "greedy_path",
        set_size: int = 8,
        sets_per_batch: int = 16,
        latent_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 1,
        epochs: int = 800,
        lr: float = 1e-3,
        subsampling: float = 0.25,
        points_per_step: int = 256,
        seed: int = 0,
        device: Optional[str] = None,
        record_every: Optional[int] = None,
        sampling: str = "uniform",
        knn: int = 10,
        lr_schedule: str = "constant",
        weights=None,
        geo_knn: int = 10,
        geo_graph: str = "knn",
    ):
        self.weights = weights
        self.geo_knn = geo_knn
        self.geo_graph = geo_graph
        self.sampling = sampling
        self.knn = knn
        self.lr_schedule = lr_schedule
        self.heuristic = heuristic
        self.set_size = set_size
        self.sets_per_batch = sets_per_batch
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.subsampling = subsampling
        self.points_per_step = points_per_step
        self.seed = seed
        self.device = device
        self.record_every = record_every

    # -- helpers --------------------------------------------------------------------------------
    @property
    def heuristics_(self) -> List[Heuristic]:
        return parse_heuristics(self.heuristic)

    def schedule(self, n_train: int) -> dict:
        """Batches per epoch, batches per optimizer step (K) and total optimizer steps."""
        B, N = self.sets_per_batch, self.set_size
        batches_per_epoch = max(1, math.ceil(n_train * self.subsampling / (B * N)))
        K = min(batches_per_epoch, max(1, self.points_per_step // (B * N)))
        steps_per_epoch = math.ceil(batches_per_epoch / K)
        return dict(batches_per_epoch=batches_per_epoch, batches_per_step=K,
                    steps_per_epoch=steps_per_epoch, total_steps=self.epochs * steps_per_epoch)

    def _validate(self, n_train: int, input_dim: int) -> None:
        hs = self.heuristics_
        for h in hs:
            h.check(self.set_size, self.latent_dim, input_dim)
        w = self.weights
        if not (w is None or w in WEIGHTINGS or (isinstance(w, (list, tuple)) and len(w) == len(hs)
                                                  and all(float(x) >= 0 for x in w) and sum(map(float, w)) > 0)):
            raise ValueError(f"weights must be None, one of {WEIGHTINGS}, or {len(hs)} non-negative numbers")
        if self.set_size > n_train:
            raise ValueError(f"set_size N = {self.set_size} exceeds the {n_train} training samples")
        if self.sets_per_batch < 2:
            raise ValueError("sets_per_batch must be >= 2 for batch standardization")
        if self.sets_per_batch == 2:
            warnings.warn("sets_per_batch = 2: standardized values are always +-1, so only the order "
                          "of the two heuristic values is learned", stacklevel=3)
        if self.sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {SAMPLING_MODES}")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be 'constant' or 'cosine'")

    def _sample_sets(self, X: torch.Tensor, n_sets: int, gen: torch.Generator) -> torch.Tensor:
        """Indices of `n_sets` sets of `set_size` distinct rows of X: (n_sets, N)."""
        if self.sampling == "uniform":
            return sample_uniform(X.shape[0], n_sets, self.set_size, gen, X.device)
        if self.sampling == "uniform_sparse":
            return sample_uniform_sparse(X.shape[0], n_sets, self.set_size, gen, X.device)
        return sample_local(self.knn_graph_, n_sets, self.set_size, self.sampling, gen)

    # -- API ------------------------------------------------------------------------------------
    def fit(self, X, y=None) -> "SHE":
        device = resolve_device(self.device)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
        n_train, input_dim = X.shape
        self._validate(n_train, input_dim)

        torch.manual_seed(self.seed)
        self.encoder_: nn.Module = mlp_encoder(input_dim, self.latent_dim, self.hidden_dim, self.num_layers).to(device)
        self.schedule_ = self.schedule(n_train)
        self.history_: List[dict] = []
        self.n_features_in_ = input_dim

        total = self.schedule_["total_steps"]
        if total == 0:
            self.encoder_.eval()
            return self

        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed)
        if self.sampling in ("knn_tree", "knn_walk"):
            self.knn_graph_ = knn_graph(X, self.knn)
        hs = self.heuristics_
        G = None
        if any(h.input_distances for h in hs):
            G, self.geodesic_info_ = geodesic_distances(X, self.geo_knn, self.geo_graph)
        params = list(self.encoder_.parameters())
        log_var = None
        if self.weights == "uncertainty":
            log_var = torch.zeros(len(hs), device=device, requires_grad=True)
            params.append(log_var)
            w = None
        elif isinstance(self.weights, (list, tuple)):
            w = torch.tensor([float(x) for x in self.weights], device=device)
            w = w / w.sum()
        else:
            w = torch.full((len(hs),), 1.0 / len(hs), device=device)
        opt = torch.optim.Adam(params, lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total) if self.lr_schedule == "cosine" else None
        K, B, N = self.schedule_["batches_per_step"], self.sets_per_batch, self.set_size
        every = self.record_every or max(1, total // 50)

        self.encoder_.train()
        for step in range(total):
            idx = self._sample_sets(X, K * B, gen)                        # (K*B, N)
            S = X[idx]                                                    # (K*B, N, D)
            DX = G[idx[:, :, None], idx[:, None, :]] if G is not None else None
            Z = self.encoder_(S.reshape(-1, input_dim)).reshape(K * B, N, self.latent_dim)
            losses = []
            for h in hs:
                v_in, v_out = h(S, Z, DX if h.input_distances else None)
                losses.append(torch.mean((standardize(v_out.view(K, B)) - standardize(v_in.view(K, B)).detach()) ** 2))
            L = torch.stack(losses)
            if log_var is not None:
                objective = (0.5 * torch.exp(-log_var) * L + 0.5 * log_var).sum()
                loss = L.mean()
            else:
                loss = objective = (w * L).sum()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            if step % every == 0 or step == total - 1:
                with torch.no_grad():
                    grad = torch.sqrt(sum((p.grad ** 2).sum() for p in self.encoder_.parameters() if p.grad is not None))
                rec = dict(step=step, loss=loss.item(), grad_norm=grad.item(), lr=opt.param_groups[0]["lr"])
                if len(hs) > 1:
                    rec.update({f"loss_{h.name}": l.item() for h, l in zip(hs, L)})
                    if log_var is not None:
                        rec.update({f"weight_{h.name}": float(torch.exp(-v)) for h, v in zip(hs, log_var.detach())})
                self.history_.append(rec)
            opt.step()
            if sched is not None:
                sched.step()
        self.knn_graph_ = None          # not needed after training; frees memory
        if log_var is not None:
            self.weights_ = {h.name: float(torch.exp(-v)) for h, v in zip(hs, log_var.detach())}
        self.encoder_.eval()
        return self

    @torch.no_grad()
    def transform(self, X, batch_size: int = 8192) -> np.ndarray:
        if not hasattr(self, "encoder_"):
            raise RuntimeError("SHE must be fitted before transform")
        device = next(self.encoder_.parameters()).device
        X = np.asarray(X, dtype=np.float32)
        out = [self.encoder_(torch.as_tensor(X[i:i + batch_size], device=device)).cpu().numpy()
               for i in range(0, len(X), batch_size)]
        return np.concatenate(out) if out else np.zeros((0, self.latent_dim), np.float32)

    def fit_transform(self, X, y=None) -> np.ndarray:
        return self.fit(X).transform(X)

    def get_params(self) -> dict:
        return {k: getattr(self, k) for k in (
            "heuristic", "set_size", "sets_per_batch", "latent_dim", "hidden_dim", "num_layers", "epochs",
            "lr", "subsampling", "points_per_step", "seed", "sampling", "knn", "lr_schedule", "weights", "geo_knn", "geo_graph")}
