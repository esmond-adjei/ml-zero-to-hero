import numpy as np

from forge.tensor import Tensor


class Module:
    training: bool = True

    def parameters(self) -> list[Tensor]:
        """All trainable tensors, found recursively in attributes."""
        raise NotImplementedError

    def zero_grad(self) -> None:
        raise NotImplementedError

    def train(self) -> None:
        raise NotImplementedError

    def eval(self) -> None:
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Linear(Module):
    def __init__(self, n_in: int, n_out: int, bias: bool = True, rng: np.random.Generator | None = None): ...

    def forward(self, x: Tensor) -> Tensor:
        """(N, n_in) -> (N, n_out)."""
        raise NotImplementedError


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class Sequential(Module):
    def __init__(self, *layers: Module): ...

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
