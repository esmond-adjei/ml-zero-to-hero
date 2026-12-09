import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


class RNNCell(Module):
    def __init__(self, input_size: int, hidden_size: int, rng: np.random.Generator | None = None): ...

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        """(B, D), (B, H) -> (B, H)."""
        raise NotImplementedError


class LSTMCell(Module):
    def __init__(self, input_size: int, hidden_size: int, forget_bias: float = 1.0, rng: np.random.Generator | None = None): ...

    def forward(self, x: Tensor, state: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        """(B, D), (h (B, H), c (B, H)) -> (h', c')."""
        raise NotImplementedError


class GRUCell(Module):
    def __init__(self, input_size: int, hidden_size: int, rng: np.random.Generator | None = None): ...

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        raise NotImplementedError


def unroll(cell: Module, xs: Tensor, state):
    """xs (B, T, D), initial state -> (outputs (B, T, H), final state)."""
    raise NotImplementedError
