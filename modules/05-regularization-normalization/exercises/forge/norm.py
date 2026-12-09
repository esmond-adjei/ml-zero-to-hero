from forge.nn import Module
from forge.tensor import Tensor


class BatchNorm1d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1): ...

    def forward(self, x: Tensor) -> Tensor:
        """(N, D) -> (N, D); batch stats in train mode, running stats in eval mode."""
        raise NotImplementedError


def batchnorm_fused_backward(dout, cache) -> tuple:
    """Hand-derived single-op backward -> (dx, dgamma, dbeta); compare against autograd."""
    raise NotImplementedError


class LayerNorm(Module):
    def __init__(self, num_features: int, eps: float = 1e-5): ...

    def forward(self, x: Tensor) -> Tensor:
        """(..., D) -> (..., D), normalised over the last axis."""
        raise NotImplementedError
