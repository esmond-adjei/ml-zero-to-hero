import torch


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float, num_classes: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, C, H, W), (B,) -> (mixed images, soft targets (B, num_classes))."""
    raise NotImplementedError


def cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float, num_classes: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError


def soft_target_ce(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError
