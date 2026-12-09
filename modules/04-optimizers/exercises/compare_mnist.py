import numpy as np


def lr_range_test(make_model, make_optimizer, X: np.ndarray, y: np.ndarray, lr_min: float, lr_max: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (lrs (steps,), losses (steps,)) with the LR growing exponentially."""
    raise NotImplementedError


def train_with(make_model, make_optimizer, schedule, data, epochs: int, batch_size: int, seed: int) -> dict:
    """-> {'train_loss': [...per step], 'test_acc': [...per epoch]}."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
