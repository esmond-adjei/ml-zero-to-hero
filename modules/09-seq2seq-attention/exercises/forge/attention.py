import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


def masked_softmax(scores: Tensor, mask: np.ndarray | None, axis: int = -1) -> Tensor:
    """Masked positions (mask False) get exactly zero probability."""
    raise NotImplementedError


class AdditiveAttention(Module):
    def __init__(self, query_dim: int, key_dim: int, attn_dim: int): ...

    def forward(self, query: Tensor, keys: Tensor, mask: np.ndarray | None = None) -> tuple[Tensor, Tensor]:
        """(B, Dq), (B, T, Dk), (B, T) -> (context (B, Dk), weights (B, T))."""
        raise NotImplementedError


def dot_product_attention(query: Tensor, keys: Tensor, values: Tensor, mask: np.ndarray | None = None) -> tuple[Tensor, Tensor]:
    """(B, D), (B, T, D), (B, T, Dv) -> (context (B, Dv), weights (B, T))."""
    raise NotImplementedError
