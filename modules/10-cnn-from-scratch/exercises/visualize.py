import numpy as np


def plot_filters(w: np.ndarray, path: str) -> None:
    """(F, C, KH, KW) -> grid image of the filters."""
    raise NotImplementedError


def plot_feature_maps(maps: np.ndarray, path: str) -> None:
    """(F, H, W) activations of one image -> grid image."""
    raise NotImplementedError
