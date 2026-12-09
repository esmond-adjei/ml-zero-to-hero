import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., dim) -> (..., dim)."""
        raise NotImplementedError


def precompute_rope(head_dim: int, max_len: int, base: float = 10000.0, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (cos (max_len, head_dim // 2), sin (max_len, head_dim // 2))."""
    raise NotImplementedError


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """(B, H, T, head_dim) -> same shape; check which pairing convention your checkpoint uses."""
    raise NotImplementedError


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, H_kv, T, d) -> (B, H_kv * n_rep, T, d)."""
    raise NotImplementedError


class GQAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, max_len: int, rope_base: float = 10000.0): ...

    def forward(self, x: torch.Tensor, positions: torch.Tensor, kv_cache=None) -> torch.Tensor:
        """(B, T, dim) -> (B, T, dim), causal."""
        raise NotImplementedError
