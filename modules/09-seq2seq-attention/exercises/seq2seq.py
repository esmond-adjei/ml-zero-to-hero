import numpy as np

from forge.nn import Module
from forge.tensor import Tensor


class Encoder(Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, bidirectional: bool = True): ...

    def forward(self, src: np.ndarray, src_mask: np.ndarray) -> tuple[Tensor, Tensor]:
        """(B, S) -> (annotations (B, S, H_enc), initial decoder state)."""
        raise NotImplementedError


class Decoder(Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, enc_dim: int, use_attention: bool = True): ...

    def forward(self, tgt_in: np.ndarray, annotations: Tensor, src_mask: np.ndarray, state) -> tuple[Tensor, list[Tensor]]:
        """Teacher-forced: (B, T) -> (logits (B, T, V), attention weights per step)."""
        raise NotImplementedError


def greedy_decode(encoder: Encoder, decoder: Decoder, src: np.ndarray, src_mask: np.ndarray, sos: int, eos: int, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (token ids (B, <=max_len), attention (B, T_out, S))."""
    raise NotImplementedError


def beam_decode(encoder: Encoder, decoder: Decoder, src: np.ndarray, sos: int, eos: int, max_len: int, beam: int) -> list[int]:
    """Single example -> best token sequence."""
    raise NotImplementedError


def exact_match(pred: list[str], target: list[str]) -> float:
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
