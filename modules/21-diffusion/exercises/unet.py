import torch
import torch.nn as nn


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """(B,) int -> (B, dim) sinusoidal embedding."""
    raise NotImplementedError


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1): ...

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """(B, in_ch, H, W), (B, time_dim) -> (B, out_ch, H, W)."""
        raise NotImplementedError


class AttentionBlock(nn.Module):
    def __init__(self, ch: int, heads: int = 4): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, ch, H, W) -> same; self-attention over the H*W positions."""
        raise NotImplementedError


class UNet(nn.Module):
    def __init__(self, in_ch: int = 1, base_ch: int = 64, ch_mults: tuple[int, ...] = (1, 2, 2), attn_res: tuple[int, ...] = (7,), num_classes: int | None = None): ...

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """(B, C, H, W), (B,), optional (B,) labels -> predicted noise (B, C, H, W)."""
        raise NotImplementedError
