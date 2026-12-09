import numpy as np


class Perceptron:
    def __init__(self, n_features: int, lr: float = 1.0): ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(N, D) -> (N,) labels in {-1, +1}."""
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int) -> list[int]:
        """(N, D), (N,) in {-1, +1} -> mistakes per epoch."""
        raise NotImplementedError
