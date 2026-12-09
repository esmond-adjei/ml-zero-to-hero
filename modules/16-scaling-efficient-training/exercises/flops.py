def count_params(n_layer: int, n_embd: int, vocab_size: int, block_size: int, tied: bool = True) -> int:
    """Closed-form parameter count for your GPT; must equal sum(p.numel())."""
    raise NotImplementedError


def train_flops_per_token(n_params: int, n_layer: int, n_embd: int, seq_len: int, include_attention: bool = True) -> float:
    raise NotImplementedError


def training_memory_bytes(n_params: int, batch_size: int, seq_len: int, n_layer: int, n_embd: int, n_head: int, dtype_bytes: int, optimizer: str = "adamw") -> dict[str, float]:
    """-> {'weights', 'grads', 'optimizer', 'activations', 'total'} in bytes."""
    raise NotImplementedError


def chinchilla_allocation(compute_flops: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """C -> (N_opt params, D_opt tokens) assuming C ≈ 6ND."""
    raise NotImplementedError


def mfu(tokens_per_sec: float, flops_per_token: float, peak_flops: float) -> float:
    raise NotImplementedError
