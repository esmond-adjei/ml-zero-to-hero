import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, d_model) -> same shape with encodings added."""
        raise NotImplementedError


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, pre_norm: bool = False): ...

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, pre_norm: bool = False): ...

    def forward(self, y: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError


class Transformer(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3, d_ff: int = 512, dropout: float = 0.1, tie_weights: bool = True): ...

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        """(B, S) -> memory (B, S, d_model)."""
        raise NotImplementedError

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        """(B, T) -> logits (B, T, tgt_vocab)."""
        raise NotImplementedError

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError


@torch.no_grad()
def greedy_decode(model: Transformer, src: torch.Tensor, src_mask: torch.Tensor | None, sos: int, eos: int, max_len: int) -> torch.Tensor:
    raise NotImplementedError
