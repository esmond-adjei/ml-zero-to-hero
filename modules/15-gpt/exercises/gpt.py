from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig): ...

    def forward(self, x: torch.Tensor, kv_cache=None) -> torch.Tensor:
        """(B, T, C) -> (B, T, C)."""
        raise NotImplementedError


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig): ...

    def forward(self, x: torch.Tensor, kv_cache=None) -> torch.Tensor:
        raise NotImplementedError


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig): ...

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, T) -> (logits (B, T, V), mean CE loss or None)."""
        raise NotImplementedError

    def num_params(self, non_embedding: bool = True) -> int:
        raise NotImplementedError
