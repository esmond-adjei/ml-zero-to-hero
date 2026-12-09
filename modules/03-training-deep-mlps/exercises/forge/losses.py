import numpy as np

from forge.tensor import Tensor


def log_softmax(logits: Tensor, axis: int = -1) -> Tensor:
    """(N, K) -> (N, K) log-probabilities, stable for logits of size 1e4."""
    raise NotImplementedError


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """(N, K) logits, (N,) int targets -> scalar mean NLL."""
    raise NotImplementedError


def mse(pred: Tensor, target: Tensor | np.ndarray) -> Tensor:
    """Same shapes -> scalar mean squared error."""
    raise NotImplementedError
