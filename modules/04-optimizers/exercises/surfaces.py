import numpy as np


def rosenbrock(xy: np.ndarray) -> tuple[float, np.ndarray]:
    """(2,) -> (f(x, y), grad (2,)) for the Rosenbrock function with a=1, b=100."""
    raise NotImplementedError


def ill_conditioned_quadratic(xy: np.ndarray, condition: float = 50.0) -> tuple[float, np.ndarray]:
    """(2,) -> (f, grad) for a quadratic bowl whose axes differ in curvature by `condition`."""
    raise NotImplementedError


def run_trajectory(fn, make_optimizer, start: np.ndarray, steps: int) -> np.ndarray:
    """-> (steps + 1, 2) positions visited, using your forge optimizer on a 2-element Tensor."""
    raise NotImplementedError


def plot_trajectories(fn, trajectories: dict[str, np.ndarray], path: str) -> None:
    """Contour plot of fn with one line per optimizer."""
    raise NotImplementedError
