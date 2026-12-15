"""Encoder networks shared by SHE and the neural baselines, so architectures match exactly."""
from __future__ import annotations

import torch.nn as nn


def hidden_width(input_dim: int, latent_dim: int, hidden_dim: int = 128) -> int:
    """
    Hidden width max(2U, H), independent of the input size D. (An earlier rule capped it at D, which
    left 4 hidden units for 3-D manifolds: too few to unroll a swiss roll.) `input_dim` is kept in the signature so callers need not change.
    """
    return max(2 * latent_dim, hidden_dim)


def mlp_encoder(input_dim: int, latent_dim: int, hidden_dim: int = 128, num_layers: int = 1) -> nn.Sequential:
    """`num_layers` hidden layers of Linear -> LayerNorm -> ReLU, then a linear map to the latent space."""
    width = hidden_width(input_dim, latent_dim, hidden_dim)
    layers, prev = [], input_dim
    for _ in range(num_layers):
        layers += [nn.Linear(prev, width), nn.LayerNorm(width), nn.ReLU()]
        prev = width
    layers.append(nn.Linear(prev, latent_dim))
    return nn.Sequential(*layers)
