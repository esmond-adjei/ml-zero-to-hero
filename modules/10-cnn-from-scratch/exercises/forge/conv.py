import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


def conv_output_size(size: int, kernel: int, stride: int, pad: int) -> int:
    """conv_output_size(28, 5, 1, 2) -> 28."""
    raise NotImplementedError


def conv2d_naive(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 0) -> np.ndarray:
    """(N, C, H, W), (F, C, KH, KW), (F,) -> (N, F, OH, OW), using explicit loops."""
    raise NotImplementedError


def im2col(x: np.ndarray, kh: int, kw: int, stride: int, pad: int) -> np.ndarray:
    """(N, C, H, W) -> (N * OH * OW, C * KH * KW)."""
    raise NotImplementedError


def col2im(cols: np.ndarray, x_shape: tuple[int, int, int, int], kh: int, kw: int, stride: int, pad: int) -> np.ndarray:
    """Inverse scatter of im2col (overlaps are summed) -> (N, C, H, W)."""
    raise NotImplementedError


class Conv2d(Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1, pad: int = 0, rng: np.random.Generator | None = None): ...

    def forward(self, x: Tensor) -> Tensor:
        """(N, C, H, W) -> (N, F, OH, OW) via im2col."""
        raise NotImplementedError


class MaxPool2d(Module):
    def __init__(self, kernel: int, stride: int | None = None): ...

    def forward(self, x: Tensor) -> Tensor:
        """(N, C, H, W) -> (N, C, OH, OW); gradient routes to the argmax only."""
        raise NotImplementedError


class Flatten(Module):
    def forward(self, x: Tensor) -> Tensor:
        """(N, ...) -> (N, prod(...))."""
        raise NotImplementedError
