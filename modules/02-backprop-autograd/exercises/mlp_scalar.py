import random

from forge.scalar import Value


class Module:
    def parameters(self) -> list[Value]:
        raise NotImplementedError

    def zero_grad(self) -> None:
        raise NotImplementedError


class Neuron(Module):
    def __init__(self, n_in: int, nonlin: bool = True, rng: random.Random | None = None): ...

    def __call__(self, x: list[Value | float]) -> Value:
        """n_in inputs -> one activation."""
        raise NotImplementedError


class Layer(Module):
    def __init__(self, n_in: int, n_out: int, nonlin: bool = True, rng: random.Random | None = None): ...

    def __call__(self, x: list[Value | float]) -> list[Value]:
        """n_in inputs -> n_out activations."""
        raise NotImplementedError


class MLP(Module):
    def __init__(self, n_in: int, sizes: list[int], rng: random.Random | None = None):
        """MLP(2, [16, 16, 1]) -> 2 inputs, two hidden layers of 16, one linear output."""

    def __call__(self, x: list[Value | float]) -> list[Value] | Value:
        raise NotImplementedError
