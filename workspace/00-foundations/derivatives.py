from typing import Callable

import numpy as np


def forward_diff(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """f, x -> approximate f'(x) using a forward difference."""
    raise NotImplementedError


def central_diff(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """f, x -> approximate f'(x) using a central difference."""
    raise NotImplementedError


def error_vs_h(f: Callable[[float], float], df: Callable[[float], float], x: float, hs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """hs (K,) -> (forward errors (K,), central errors (K,)); plot both on log-log axes."""
    raise NotImplementedError
