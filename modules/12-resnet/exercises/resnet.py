import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, shortcut: str = "A"): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, in_ch, H, W) -> (N, out_ch, H/stride, W/stride), with identity/shortcut added."""
        raise NotImplementedError


class PlainBlock(nn.Module):
    """BasicBlock without the shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class CifarNet(nn.Module):
    def __init__(self, n: int, residual: bool, num_classes: int = 10):
        """Depth 6n + 2: n=3 -> 20 layers, n=9 -> 56 layers."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 3, 32, 32) -> (N, 10)."""
        raise NotImplementedError


def init_weights(model: nn.Module) -> None:
    """Kaiming init for convs, as in the paper."""
    raise NotImplementedError
