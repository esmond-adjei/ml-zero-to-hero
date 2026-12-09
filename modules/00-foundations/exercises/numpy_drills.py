import numpy as np


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """(N,) int -> (N, num_classes) float; one_hot([2, 0], 3) -> [[0,0,1],[1,0,0]]."""
    raise NotImplementedError


def standardize(X: np.ndarray) -> np.ndarray:
    """(N, D) -> (N, D) with each column mean 0, std 1."""
    raise NotImplementedError


def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(N, D), (M, D) -> (N, M) squared Euclidean distances, no Python loops."""
    raise NotImplementedError


def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(N, D), (M, D) -> (N, M) cosine similarities in [-1, 1]."""
    raise NotImplementedError


def batched_matvec(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(B, N, D), (B, D) -> (B, N): M[b] @ v[b] for every b, no loops."""
    raise NotImplementedError


def argmax_accuracy(scores: np.ndarray, y: np.ndarray) -> float:
    """(N, K) scores, (N,) labels -> fraction where argmax(scores) == y."""
    raise NotImplementedError
