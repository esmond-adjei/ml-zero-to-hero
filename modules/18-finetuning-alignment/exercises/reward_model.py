import torch
import torch.nn as nn


class RewardModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_dim: int): ...

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, T) -> (B,) scalar reward read at the last real token."""
        raise NotImplementedError


def pairwise_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """(B,), (B,) -> scalar Bradley-Terry loss."""
    raise NotImplementedError


def pairwise_accuracy(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> float:
    raise NotImplementedError
