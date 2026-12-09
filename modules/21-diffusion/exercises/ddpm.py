import torch


def training_loss(model, x0: torch.Tensor, sched: dict[str, torch.Tensor], y: torch.Tensor | None = None) -> torch.Tensor:
    """Algorithm 1 -> scalar loss."""
    raise NotImplementedError


@torch.no_grad()
def ancestral_sample(model, shape: tuple[int, ...], sched: dict[str, torch.Tensor], device: torch.device, y: torch.Tensor | None = None, return_trajectory: bool = False):
    """Algorithm 2 -> x_0 (B, C, H, W) in [-1, 1] (and optionally intermediate x_t)."""
    raise NotImplementedError


@torch.no_grad()
def ddim_sample(model, shape: tuple[int, ...], sched: dict[str, torch.Tensor], steps: int, eta: float, device: torch.device) -> torch.Tensor:
    raise NotImplementedError


class EMA:
    """Exponential moving average of model weights for sampling."""

    def __init__(self, model, decay: float = 0.999): ...

    def update(self, model) -> None:
        raise NotImplementedError
