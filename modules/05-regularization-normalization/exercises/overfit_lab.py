import numpy as np


def small_split(X: np.ndarray, y: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """-> n examples with balanced classes."""
    raise NotImplementedError


def run_config(config: dict, data: dict, seed: int) -> dict:
    """config like {'weight_decay': 1e-4, 'dropout': 0.5, 'augment': True, 'early_stop': True} -> {'train_acc', 'val_acc', 'curves'}."""
    raise NotImplementedError


def results_table(results: dict[str, dict]) -> str:
    """-> markdown table of configs vs train/val accuracy and gap."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
