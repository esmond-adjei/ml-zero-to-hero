import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


class Embedding(Module):
    def __init__(self, num_embeddings: int, dim: int, rng: np.random.Generator | None = None): ...

    def forward(self, idx: np.ndarray) -> Tensor:
        """(B, T) int -> (B, T, dim); backward scatter-adds into the weight's grad."""
        raise NotImplementedError
