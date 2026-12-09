import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_ch: int, dim: int, use_conv: bool = False): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, (H/p)*(W/p), dim)."""
        raise NotImplementedError


class ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0, drop_path: float = 0.0): ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ViT(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_ch: int, num_classes: int, dim: int, depth: int, heads: int, mlp_ratio: float = 4.0, pool: str = "cls"): ...

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, 1 + N, dim) after the final norm."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, num_classes)."""
        raise NotImplementedError


def interpolate_pos_embed(pos_embed: torch.Tensor, new_grid: int) -> torch.Tensor:
    """(1, 1 + g*g, dim) -> (1, 1 + new_grid**2, dim), CLS position untouched."""
    raise NotImplementedError
