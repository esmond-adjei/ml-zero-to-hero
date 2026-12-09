import numpy as np

from forge.nn import Module
from forge.optim import Optimizer
from forge.tensor import Tensor


class Dropout(Module):
    def __init__(self, p: float, rng: np.random.Generator | None = None): ...

    def forward(self, x: Tensor) -> Tensor:
        """Same shape; identity in eval mode, expected value preserved in train mode."""
        raise NotImplementedError


def l2_penalty(params: list[Tensor], lam: float) -> Tensor:
    """-> scalar lam * sum of squared weights."""
    raise NotImplementedError


class AdamW(Optimizer):
    def __init__(self, params: list[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 1e-2): ...
