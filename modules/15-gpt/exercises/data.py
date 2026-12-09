import numpy as np
import torch


def tokenize_to_bin(text_path: str, out_path: str, encode) -> int:
    """Writes a flat uint16 token array to out_path; returns the token count."""
    raise NotImplementedError


def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: torch.device, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (x (B, T), y (B, T)) where y is x shifted left by one."""
    raise NotImplementedError
