import numpy as np


def model_configs_for_budget(compute_flops: float, sizes: list[int]) -> list[dict]:
    """-> one config per target param count, with the token budget implied by C ≈ 6ND."""
    raise NotImplementedError


def run_sweep(budgets: list[float], sizes: list[int]) -> list[dict]:
    """-> records {'C', 'N', 'D', 'final_val_loss'}; persist to JSON as you go."""
    raise NotImplementedError


def fit_isoflop_minimum(N: np.ndarray, L: np.ndarray) -> float:
    """Fits a parabola in log N -> N at the minimum loss."""
    raise NotImplementedError


def fit_power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """y ≈ k * x**a -> (k, a) via least squares in log space."""
    raise NotImplementedError


def plot_isoflops(records: list[dict], path: str) -> None:
    raise NotImplementedError
