import numpy as np


def add_bias_column(X: np.ndarray) -> np.ndarray:
    """(N, D) -> (N, D+1) with a trailing column of ones."""
    raise NotImplementedError


def fit_closed_form(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(N, D), (N,) -> w (D,) solving the normal equations."""
    raise NotImplementedError


def mse(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """(N, D), (N,), (D,) -> mean squared error."""
    raise NotImplementedError


def mse_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(N, D), (N,), (D,) -> dMSE/dw (D,)."""
    raise NotImplementedError


def fit_gd(X: np.ndarray, y: np.ndarray, lr: float, steps: int) -> tuple[np.ndarray, list[float]]:
    """-> (w (D,), loss per step)."""
    raise NotImplementedError
