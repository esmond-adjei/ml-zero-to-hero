import torch


def linear_betas(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """-> (T,)."""
    raise NotImplementedError


def cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
    """-> (T,) following Nichol & Dhariwal (2021)."""
    raise NotImplementedError


def precompute(betas: torch.Tensor) -> dict[str, torch.Tensor]:
    """-> every per-timestep coefficient Algorithms 1 and 2 need, each (T,)."""
    raise NotImplementedError


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, sched: dict[str, torch.Tensor]) -> torch.Tensor:
    """(B, C, H, W), (B,) int, (B, C, H, W) -> x_t (B, C, H, W)."""
    raise NotImplementedError
