import numpy as np


def make_batch(batch_size: int, seq_len: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """-> X (B, T, 2): [random value, marker], exactly two markers set; y (B,) sum of the marked values."""
    raise NotImplementedError


def baseline_mse() -> float:
    """MSE of always predicting the mean target; derive the value."""
    raise NotImplementedError


def run(cell_type: str, seq_len: int, hidden: int, steps: int, lr: float, seed: int) -> list[float]:
    """-> MSE per step for 'rnn' | 'lstm' | 'gru'."""
    raise NotImplementedError
