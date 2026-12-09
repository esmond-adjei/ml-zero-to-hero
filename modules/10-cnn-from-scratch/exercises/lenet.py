import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


class LeNet5(Module):
    def __init__(self, num_classes: int = 10, rng: np.random.Generator | None = None): ...

    def forward(self, x: Tensor) -> Tensor:
        """(N, 1, 28, 28) -> (N, 10) logits."""
        raise NotImplementedError


def count_params(model: Module) -> int:
    raise NotImplementedError


def shift_images(images: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """(N, H, W) -> (N, H, W) translated, zero-filled."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
