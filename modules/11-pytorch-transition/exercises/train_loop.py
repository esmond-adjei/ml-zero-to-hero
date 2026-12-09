import torch
from torch.utils.data import DataLoader, Dataset


class MNISTFromIDX(Dataset):
    """Wraps your forge.data.load_mnist arrays."""

    def __init__(self, images, labels, transform=None): ...

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        """-> ((1, 28, 28) float tensor, label)."""
        raise NotImplementedError


def train_one_epoch(model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    """-> mean loss."""
    raise NotImplementedError


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """-> (loss, accuracy)."""
    raise NotImplementedError


def save_checkpoint(path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, rng_state: dict) -> None:
    raise NotImplementedError


def load_checkpoint(path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """-> epoch to resume from; restores RNG state too."""
    raise NotImplementedError
