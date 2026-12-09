import torch


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    raise NotImplementedError


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """(B, V) -> (B, V) with all but the k largest set to -inf."""
    raise NotImplementedError


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """(B, V) -> (B, V) keeping the smallest set whose probability mass >= p."""
    raise NotImplementedError


class KVCache:
    def __init__(self, n_layer: int, batch_size: int, n_head: int, max_len: int, head_dim: int, device: torch.device, dtype: torch.dtype): ...

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Appends (B, H, T_new, d) -> returns all keys/values so far."""
        raise NotImplementedError


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None, use_cache: bool = True) -> torch.Tensor:
    """(B, T) -> (B, T + max_new_tokens)."""
    raise NotImplementedError
