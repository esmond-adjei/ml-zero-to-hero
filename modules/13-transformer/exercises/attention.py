import torch
import torch.nn as nn


def causal_mask(T: int, device: torch.device | None = None) -> torch.Tensor:
    """-> (T, T) bool, True where attention is allowed; causal_mask(3) -> lower-triangular."""
    raise NotImplementedError


def padding_mask(lengths: torch.Tensor, T: int) -> torch.Tensor:
    """(B,) lengths -> (B, 1, 1, T) bool, True for real tokens."""
    raise NotImplementedError


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None, dropout_p: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, H, Tq, d), (B, H, Tk, d), (B, H, Tk, dv), mask broadcastable to (B, H, Tq, Tk) -> (out (B, H, Tq, dv), weights (B, H, Tq, Tk))."""
    raise NotImplementedError


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0): ...

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """(B, Tq, d_model), (B, Tk, d_model) -> (B, Tq, d_model); self-attention when x_q is x_kv."""
        raise NotImplementedError
