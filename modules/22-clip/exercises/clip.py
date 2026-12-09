import torch
import torch.nn as nn


class TextTransformer(nn.Module):
    def __init__(self, vocab_size: int, context_len: int, width: int, layers: int, heads: int): ...

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, L) -> (B, width) features read at each sequence's end-of-text token."""
        raise NotImplementedError


class CLIP(nn.Module):
    def __init__(self, image_encoder: nn.Module, image_width: int, text_encoder: TextTransformer, text_width: int, embed_dim: int, init_temperature: float = 0.07): ...

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, embed_dim) L2-normalised."""
        raise NotImplementedError

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, L) -> (B, embed_dim) L2-normalised."""
        raise NotImplementedError

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> (image_emb, text_emb, logit_scale)."""
        raise NotImplementedError
