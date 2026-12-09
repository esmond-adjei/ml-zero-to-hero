from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class LlamaConfig:
    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden_dim: int
    max_len: int
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = False


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig): ...

    def forward(self, x: torch.Tensor, positions: torch.Tensor, kv_cache=None) -> torch.Tensor:
        raise NotImplementedError


class Llama(nn.Module):
    def __init__(self, cfg: LlamaConfig): ...

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, kv_cache=None, start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, T) -> (logits (B, T, V), loss or None)."""
        raise NotImplementedError
