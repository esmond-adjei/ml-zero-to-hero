import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Same shape as base(x); equals base(x) exactly at initialisation."""
        raise NotImplementedError

    def merge(self) -> None:
        raise NotImplementedError

    def unmerge(self) -> None:
        raise NotImplementedError


def inject_lora(model: nn.Module, target_names: list[str], r: int, alpha: float) -> list[str]:
    """Replaces matching nn.Linear submodules in place and freezes everything else -> replaced module names."""
    raise NotImplementedError


def trainable_fraction(model: nn.Module) -> float:
    raise NotImplementedError
