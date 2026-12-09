import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Any shape -> same shape in (0, 1); must not overflow for z = -1000."""
    raise NotImplementedError


def bce_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """(N, D), (N,) in {0, 1}, (D,), scalar -> mean binary cross-entropy."""
    raise NotImplementedError


def bce_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    """-> (dL/dw (D,), dL/db)."""
    raise NotImplementedError


def log_softmax(Z: np.ndarray) -> np.ndarray:
    """(N, K) -> (N, K), numerically stable."""
    raise NotImplementedError


def softmax_ce_loss_and_grad(X: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(N, D), (N,) int, (D, K), (K,) -> (loss, dW (D, K), db (K,))."""
    raise NotImplementedError


def fit_softmax(X: np.ndarray, y: np.ndarray, num_classes: int, lr: float, epochs: int, batch_size: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """-> (W, b, loss history) trained with mini-batch gradient descent."""
    raise NotImplementedError
