from typing import Iterator

import numpy as np


def load_idx(path: str) -> np.ndarray:
    """Path to an IDX file (.gz or raw) -> array with the shape stored in its header."""
    raise NotImplementedError


def load_mnist(data_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dir -> (X_train (60000,28,28) uint8, y_train (60000,), X_test (10000,28,28), y_test (10000,))."""
    raise NotImplementedError


def batches(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, rng: np.random.Generator) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yields (X_batch, y_batch) covering every example once per pass."""
    raise NotImplementedError
