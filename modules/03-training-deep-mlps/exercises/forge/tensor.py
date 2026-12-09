from __future__ import annotations

import numpy as np


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sums grad down to shape; unbroadcast(ones((4, 3)), (3,)) -> [4., 4., 4.]."""
    raise NotImplementedError


class Tensor:
    """An ndarray node in a computation graph: .data, .grad (same shape), parents, backward fn."""

    def __init__(self, data: np.ndarray | float, requires_grad: bool = False, _parents: tuple[Tensor, ...] = (), _op: str = ""): ...

    @property
    def shape(self) -> tuple[int, ...]:
        raise NotImplementedError

    def __add__(self, other: Tensor | float) -> Tensor:
        """Broadcasts like NumPy."""
        raise NotImplementedError

    def __mul__(self, other: Tensor | float) -> Tensor:
        raise NotImplementedError

    def __matmul__(self, other: Tensor) -> Tensor:
        """(N, D) @ (D, M) -> (N, M)."""
        raise NotImplementedError

    def __pow__(self, k: float) -> Tensor:
        raise NotImplementedError

    def __neg__(self) -> Tensor:
        raise NotImplementedError

    def __sub__(self, other: Tensor | float) -> Tensor:
        raise NotImplementedError

    def __truediv__(self, other: Tensor | float) -> Tensor:
        raise NotImplementedError

    def __radd__(self, other: float) -> Tensor:
        raise NotImplementedError

    def __rmul__(self, other: float) -> Tensor:
        raise NotImplementedError

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        raise NotImplementedError

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        raise NotImplementedError

    def max(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        raise NotImplementedError

    def exp(self) -> Tensor:
        raise NotImplementedError

    def log(self) -> Tensor:
        raise NotImplementedError

    def relu(self) -> Tensor:
        raise NotImplementedError

    def tanh(self) -> Tensor:
        raise NotImplementedError

    def sigmoid(self) -> Tensor:
        raise NotImplementedError

    def reshape(self, *shape: int) -> Tensor:
        raise NotImplementedError

    def transpose(self, *axes: int) -> Tensor:
        raise NotImplementedError

    def __getitem__(self, idx) -> Tensor:
        """Supports slices and integer-array indexing; backward scatters into zeros."""
        raise NotImplementedError

    def backward(self, grad: np.ndarray | None = None) -> None:
        """Defaults grad to ones for a scalar; fills .grad on every ancestor that requires grad."""
        raise NotImplementedError
