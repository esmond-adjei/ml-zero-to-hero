import numpy as np

from forge.scalar import Value


def make_moons(n: int, noise: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """-> X (n, 2), y (n,) in {-1, +1}: two interleaving half-circles."""
    raise NotImplementedError


def hinge_loss(scores: list[Value], y: np.ndarray) -> Value:
    """Mean max(0, 1 - y * score) over the batch."""
    raise NotImplementedError


def l2_penalty(params: list[Value], alpha: float) -> Value:
    raise NotImplementedError


def accuracy(scores: list[Value], y: np.ndarray) -> float:
    raise NotImplementedError


def train(model, X: np.ndarray, y: np.ndarray, steps: int, lr: float) -> list[float]:
    """-> loss per step; updates model parameters in place."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError("Generate data, train, plot the decision boundary.")
