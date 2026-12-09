import numpy as np


def most_similar(E: np.ndarray, word_to_id: dict[str, int], id_to_word: list[str], word: str, k: int = 10) -> list[tuple[str, float]]:
    """-> k (word, cosine) pairs, excluding the query."""
    raise NotImplementedError


def analogy(E: np.ndarray, word_to_id: dict[str, int], id_to_word: list[str], a: str, b: str, c: str, k: int = 5) -> list[str]:
    """a is to b as c is to ? -> top-k answers excluding a, b, c."""
    raise NotImplementedError


def analogy_accuracy(E: np.ndarray, word_to_id: dict[str, int], id_to_word: list[str], questions: list[tuple[str, str, str, str]]) -> float:
    raise NotImplementedError


def ppmi_svd_baseline(ids: np.ndarray, vocab_size: int, window: int, dim: int) -> np.ndarray:
    """-> (V, dim) embeddings from a PPMI co-occurrence matrix and truncated SVD."""
    raise NotImplementedError


def plot_words(E: np.ndarray, word_to_id: dict[str, int], words: list[str], path: str) -> None:
    raise NotImplementedError
