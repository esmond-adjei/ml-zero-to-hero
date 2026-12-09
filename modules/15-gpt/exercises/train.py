import torch


def configure_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, betas: tuple[float, float]) -> torch.optim.Optimizer:
    """AdamW with parameter groups; which params get weight decay is your call (justify it in NOTES.md)."""
    raise NotImplementedError


@torch.no_grad()
def estimate_loss(model: torch.nn.Module, splits: dict, eval_iters: int, batch_size: int, block_size: int, device: torch.device) -> dict[str, float]:
    raise NotImplementedError


def train(cfg: dict) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
