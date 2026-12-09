import numpy as np


def random_date_pair(rng: np.random.Generator) -> tuple[str, str]:
    """-> ('3rd of March 1999', '1999-03-03'), drawing from many human formats."""
    raise NotImplementedError


def build_vocab(strings: list[str], specials: tuple[str, ...] = ("<pad>", "<sos>", "<eos>")) -> tuple[dict[str, int], dict[int, str]]:
    raise NotImplementedError


def encode_batch(strings: list[str], stoi: dict[str, int], add_sos_eos: bool) -> tuple[np.ndarray, np.ndarray]:
    """-> (ids (B, T_max) padded, mask (B, T_max) bool, True for real tokens)."""
    raise NotImplementedError
