import numpy as np


def load_tokens(path: str, max_tokens: int | None = None) -> list[str]:
    raise NotImplementedError


def build_vocab(tokens: list[str], min_count: int) -> tuple[dict[str, int], list[str], np.ndarray]:
    """-> (word_to_id, id_to_word, counts (V,)), most frequent first."""
    raise NotImplementedError


def subsample(ids: np.ndarray, counts: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    """Drops frequent words following Mikolov et al.'s subsampling rule; returns the kept ids."""
    raise NotImplementedError


def noise_distribution(counts: np.ndarray, power: float = 0.75) -> np.ndarray:
    """(V,) counts -> (V,) probabilities."""
    raise NotImplementedError


def skipgram_pairs(ids: np.ndarray, window: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """-> (centers (P,), contexts (P,)) with a dynamic window size per position."""
    raise NotImplementedError
