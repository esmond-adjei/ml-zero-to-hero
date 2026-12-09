import numpy as np
import torch


def load_cifar10(root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpickles data_batch_1..5 and test_batch -> (X_train (50000,3,32,32) uint8, y_train, X_test (10000,3,32,32), y_test)."""
    raise NotImplementedError


def channel_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3, H, W) -> (mean (3,), std (3,)) computed on the training set only."""
    raise NotImplementedError


def random_crop_flip(x: torch.Tensor, pad: int = 4, generator: torch.Generator | None = None) -> torch.Tensor:
    """(B, 3, 32, 32) -> (B, 3, 32, 32): pad, random 32x32 crop, random horizontal flip, per image."""
    raise NotImplementedError
