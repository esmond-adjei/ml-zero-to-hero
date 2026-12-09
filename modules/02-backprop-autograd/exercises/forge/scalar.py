from __future__ import annotations


class Value:
    """A scalar in a computation graph: .data, .grad, and the parents it came from."""

    def __init__(self, data: float, _parents: tuple[Value, ...] = (), _op: str = ""): ...

    def __add__(self, other: Value | float) -> Value:
        raise NotImplementedError

    def __mul__(self, other: Value | float) -> Value:
        raise NotImplementedError

    def __pow__(self, k: float) -> Value:
        """Value(3) ** 2 -> Value(9); k is a plain number."""
        raise NotImplementedError

    def __neg__(self) -> Value:
        raise NotImplementedError

    def __sub__(self, other: Value | float) -> Value:
        raise NotImplementedError

    def __truediv__(self, other: Value | float) -> Value:
        raise NotImplementedError

    def __radd__(self, other: float) -> Value:
        raise NotImplementedError

    def __rmul__(self, other: float) -> Value:
        raise NotImplementedError

    def __rsub__(self, other: float) -> Value:
        raise NotImplementedError

    def __rtruediv__(self, other: float) -> Value:
        raise NotImplementedError

    def tanh(self) -> Value:
        raise NotImplementedError

    def relu(self) -> Value:
        raise NotImplementedError

    def exp(self) -> Value:
        raise NotImplementedError

    def log(self) -> Value:
        raise NotImplementedError

    def backward(self) -> None:
        """Sets .grad on every ancestor of self, treating self.grad as 1.0."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"Value(data={self.data}, grad={self.grad})"
