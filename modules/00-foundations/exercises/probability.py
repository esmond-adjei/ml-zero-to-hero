import numpy as np


def sample_categorical(p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """(K,) probabilities -> (n,) sampled indices; empirical frequencies should approach p."""
    raise NotImplementedError


def entropy(p: np.ndarray) -> float:
    """(K,) probabilities -> H(p) in nats; entropy([0.5, 0.5]) -> 0.693..."""
    raise NotImplementedError


def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """(K,), (K,) -> H(p, q) in nats."""
    raise NotImplementedError


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """(K,), (K,) -> KL(p || q) >= 0."""
    raise NotImplementedError


def gaussian_mle(x: np.ndarray) -> tuple[float, float]:
    """(N,) samples -> (mu, sigma) maximum-likelihood estimates."""
    raise NotImplementedError
