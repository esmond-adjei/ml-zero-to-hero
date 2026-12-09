import numpy as np


def xavier_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """-> (fan_in, fan_out) weights with Glorot's normalised-init variance."""
    raise NotImplementedError


def kaiming_normal(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """-> (fan_in, fan_out) weights with He et al.'s ReLU-preserving variance."""
    raise NotImplementedError
