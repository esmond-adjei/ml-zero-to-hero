import torch


def clip_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """(N, D), (N, D) normalised, scalar -> symmetric InfoNCE where pair i matches pair i."""
    raise NotImplementedError


def siglip_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: torch.Tensor, logit_bias: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError
