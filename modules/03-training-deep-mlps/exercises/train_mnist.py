import numpy as np

from forge.nn import Module


def preprocess(X: np.ndarray) -> np.ndarray:
    """(N, 28, 28) uint8 -> (N, 784) float, scaled sensibly."""
    raise NotImplementedError


def train_epoch(model: Module, X: np.ndarray, y: np.ndarray, lr: float, batch_size: int, rng: np.random.Generator) -> float:
    """-> mean training loss; plain SGD update inline (optimizers come in module 04)."""
    raise NotImplementedError


def evaluate(model: Module, X: np.ndarray, y: np.ndarray, batch_size: int = 1000) -> tuple[float, float]:
    """-> (loss, accuracy)."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
