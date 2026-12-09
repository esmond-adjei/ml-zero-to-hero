import numpy as np


class SkipGramNS:
    def __init__(self, vocab_size: int, dim: int, rng: np.random.Generator): ...

    def loss_and_grads(self, centers: np.ndarray, contexts: np.ndarray, negatives: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """(B,), (B,), (B, k) ids -> (mean loss, d_in_rows (B, dim), d_out_pos (B, dim), d_out_neg (B, k, dim))."""
        raise NotImplementedError

    def sgd_step(self, centers: np.ndarray, contexts: np.ndarray, negatives: np.ndarray, lr: float) -> float:
        """Sparse update of only the touched rows (beware duplicate ids); returns the loss."""
        raise NotImplementedError

    def embeddings(self) -> np.ndarray:
        """-> (V, dim) the vectors you keep."""
        raise NotImplementedError


def train(model: SkipGramNS, centers: np.ndarray, contexts: np.ndarray, noise: np.ndarray, k: int, epochs: int, batch_size: int, lr_start: float, rng: np.random.Generator) -> list[float]:
    """-> smoothed loss history; linearly decay lr to ~0."""
    raise NotImplementedError
