import numpy as np


def make_separable_2d(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """-> X (n, 2), y (n,) in {-1, +1}, linearly separable with a margin."""
    raise NotImplementedError


def make_xor(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """-> X (n, 2), y (n,) in {-1, +1} following XOR of the coordinate signs."""
    raise NotImplementedError


def plot_decision_boundary(predict_fn, X: np.ndarray, y: np.ndarray, title: str) -> None:
    """Shades predict_fn's regions over the data's bounding box and scatters the points."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError("Run each graduation experiment from here.")
