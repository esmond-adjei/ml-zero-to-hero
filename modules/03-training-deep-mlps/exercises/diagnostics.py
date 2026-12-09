import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


def layer_stats(model: Module, x: Tensor) -> list[dict]:
    """-> one dict per layer: {'name', 'act_mean', 'act_std', 'saturation', 'grad_mean', 'grad_std'}."""
    raise NotImplementedError


def plot_histograms(activations: list[np.ndarray], labels: list[str], title: str, path: str) -> None:
    """Overlaid per-layer histograms, Glorot-and-Bengio style."""
    raise NotImplementedError


def update_ratio(params_before: list[np.ndarray], params_after: list[np.ndarray]) -> list[float]:
    """-> per-parameter |update| / |weight|; ~1e-3 is healthy."""
    raise NotImplementedError
