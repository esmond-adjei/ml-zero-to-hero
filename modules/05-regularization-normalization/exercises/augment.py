import numpy as np


def random_shift(images: np.ndarray, max_shift: int, rng: np.random.Generator) -> np.ndarray:
    """(N, 28, 28) -> (N, 28, 28), each shifted by up to max_shift pixels, zero-filled."""
    raise NotImplementedError


def random_rotate(images: np.ndarray, max_degrees: float, rng: np.random.Generator) -> np.ndarray:
    """(N, 28, 28) -> (N, 28, 28); implement the rotation yourself (nearest-neighbour is fine)."""
    raise NotImplementedError
