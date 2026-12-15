"""Stochastic Heuristic Embedding (SHE): parametric embedding by matching standardized set statistics."""
from .heuristics import HEURISTICS, Heuristic, InvalidConfiguration, get_heuristic
from .encoders import mlp_encoder, hidden_width
from .model import SHE, standardize

__version__ = "2.0.0.dev0"
__all__ = ["SHE", "HEURISTICS", "Heuristic", "InvalidConfiguration", "get_heuristic",
           "mlp_encoder", "hidden_width", "standardize"]
