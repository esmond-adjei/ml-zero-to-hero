from typing import Callable

import numpy as np


def numerical_grad(f: Callable[[np.ndarray], float], x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Scalar f, x of any shape -> d f / d x of the same shape (central differences)."""
    raise NotImplementedError


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    """Two same-shape arrays -> max relative error; < 1e-6 is usually a pass."""
    raise NotImplementedError
