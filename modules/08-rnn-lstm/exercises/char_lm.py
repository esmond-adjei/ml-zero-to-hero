import numpy as np

from forge.nn import Module


def load_text(path: str) -> tuple[np.ndarray, dict[str, int], dict[int, str]]:
    """-> (encoded ids (N,), stoi, itos)."""
    raise NotImplementedError


def batch_stream(data: np.ndarray, batch_size: int, seq_len: int):
    """Yields (x (B, T), y (B, T)) where row b continues from the previous batch's row b."""
    raise NotImplementedError


class CharRNN(Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, cell: str = "lstm"): ...

    def forward(self, idx: np.ndarray, state=None):
        """(B, T) -> (logits (B, T, V), final state)."""
        raise NotImplementedError


def sample(model: CharRNN, itos: dict[int, str], stoi: dict[str, int], prompt: str, n: int, temperature: float, rng: np.random.Generator) -> str:
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
