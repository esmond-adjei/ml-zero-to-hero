import numpy as np


def load_words(path: str) -> list[str]:
    raise NotImplementedError


def build_vocab(words: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """-> (stoi, itos) with '.' as the start/end token at index 0."""
    raise NotImplementedError


def split(words: list[str], fracs: tuple[float, float, float], rng: np.random.Generator) -> tuple[list[str], list[str], list[str]]:
    raise NotImplementedError


def count_bigrams(words: list[str], stoi: dict[str, int]) -> np.ndarray:
    """-> (V, V) int counts, N[i, j] = times char j follows char i."""
    raise NotImplementedError


def to_probs(counts: np.ndarray, smoothing: float = 1.0) -> np.ndarray:
    """(V, V) -> (V, V) rows summing to 1."""
    raise NotImplementedError


def mean_nll(P: np.ndarray, words: list[str], stoi: dict[str, int]) -> float:
    """-> average negative log-likelihood per character (including the end token)."""
    raise NotImplementedError


def sample_name(P: np.ndarray, itos: dict[int, str], rng: np.random.Generator) -> str:
    raise NotImplementedError
