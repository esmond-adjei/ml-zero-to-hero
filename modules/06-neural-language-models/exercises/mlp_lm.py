import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


def build_dataset(words: list[str], block_size: int, stoi: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """-> X (N, block_size) int contexts, Y (N,) int next chars; contexts start padded with '.'."""
    raise NotImplementedError


class MLPLanguageModel(Module):
    def __init__(self, vocab_size: int, block_size: int, emb_dim: int, hidden: int, rng: np.random.Generator | None = None): ...

    def forward(self, idx: np.ndarray) -> Tensor:
        """(B, block_size) int -> (B, vocab_size) logits."""
        raise NotImplementedError


def generate(model: MLPLanguageModel, itos: dict[int, str], block_size: int, temperature: float, rng: np.random.Generator) -> str:
    raise NotImplementedError


def perplexity(mean_nll: float) -> float:
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
