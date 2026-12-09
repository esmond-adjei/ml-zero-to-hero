import numpy as np


def grad_norms_over_time(cell_type: str, seq_len: int, hidden: int, seed: int) -> np.ndarray:
    """-> (T,) norm of dL/dh_t where L depends only on the final step."""
    raise NotImplementedError


def plot(norms: dict[str, np.ndarray], path: str) -> None:
    """Log-scale y axis."""
    raise NotImplementedError
