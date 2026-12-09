import torch


def drop_labels(y: torch.Tensor, p_uncond: float, null_label: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """(B,) -> (B,) with a fraction p_uncond replaced by null_label."""
    raise NotImplementedError


def guided_eps(model, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor, null_label: int, scale: float) -> torch.Tensor:
    """-> classifier-free guided noise prediction, same shape as x_t."""
    raise NotImplementedError
